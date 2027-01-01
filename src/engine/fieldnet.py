"""Trained field reader (third vote, veto only) for Serial No, Age, Gender and House No.

A small CRNN (convolutions + BiLSTM, CTC loss) is trained by backpropagation on field crops the engine had already
confirmed with two agreeing OCR engines, plus human edits (`training/train_fieldnet.py`). It is exported to ONNX
and run here with onnxruntime (already installed for RapidOCR), so the page workers do not load PyTorch.

Rule (owner's choice, CLAUDE.md): the model NEVER sets a value. A value is still accepted only when Tesseract and
RapidOCR agree. The model can only *block* such a value: when it reads something else with a confidence at or above
the threshold chosen on rolls it was not trained on, the cell becomes yellow ("trained model reads ..."). This
catches both engines misreading the same way. Without a model file nothing changes.

Collecting training crops: set PDF2XL_SAVE_FIELD_CROPS=<folder> for a run; every single-part field crop is saved as
`p<page>_c<card>_<kind>.png` (labels are joined later from that run's run_log.json).
"""

import json
import os
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

KINDS = ("serial", "age", "gender", "house")
ALPHABET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz/-.,() "
HEIGHT = 32
MAX_WIDTH = 256
MODEL_DIR = Path(__file__).resolve().parents[2] / "models"
_lock = threading.Lock()
_state: Dict[str, Any] = {"loaded": False, "session": None, "meta": None}


def model_path() -> Path:
    return Path(os.getenv("PDF2XL_FIELD_MODEL") or (MODEL_DIR / "fieldnet.onnx"))


def prep(gray: np.ndarray) -> np.ndarray:
    """Grey crop -> float32 [HEIGHT, w] in 0..1, ink dark, aspect kept, width capped."""
    import cv2

    g = gray if gray.ndim == 2 else cv2.cvtColor(gray, cv2.COLOR_RGB2GRAY)
    h, w = g.shape[:2]
    if h < 2 or w < 2:
        return np.ones((HEIGHT, 8), np.float32)
    nw = int(round(w * HEIGHT / h))
    nw = max(8, min(MAX_WIDTH, nw))
    img = cv2.resize(g, (nw, HEIGHT), interpolation=cv2.INTER_AREA if h > HEIGHT else cv2.INTER_CUBIC)
    img = img.astype(np.float32) / 255.0
    lo, hi = np.percentile(img, 2), np.percentile(img, 98)
    if hi - lo > 0.05:
        img = np.clip((img - lo) / (hi - lo), 0, 1)
    return img


def batch(imgs: Sequence[np.ndarray]) -> Tuple[np.ndarray, List[int]]:
    """Pad prepped images to one width (white). Returns [N, 1, HEIGHT, W] and the true widths."""
    w = max(i.shape[1] for i in imgs)
    w = int(np.ceil(w / 4) * 4)
    out = np.ones((len(imgs), 1, HEIGHT, w), np.float32)
    for k, i in enumerate(imgs):
        out[k, 0, :, :i.shape[1]] = i
    return out, [i.shape[1] for i in imgs]


def ctc_decode(logp: np.ndarray) -> Tuple[str, float]:
    """Greedy CTC decode of [T, C] log-probabilities (class 0 = blank). Confidence = product of the frame maxima."""
    best = logp.argmax(1)
    conf = float(np.exp(logp.max(1).sum()))
    out, prev = [], 0
    for c in best:
        if c != prev and c != 0:
            out.append(ALPHABET[c - 1])
        prev = c
    return "".join(out), conf


def load():
    """The ONNX session and its metadata (thresholds), or (None, None) if no model is installed."""
    with _lock:
        if not _state["loaded"]:
            _state["loaded"] = True
            p = model_path()
            meta_p = p.with_suffix(".json")
            if p.exists() and meta_p.exists():
                import onnxruntime as ort

                so = ort.SessionOptions()
                so.intra_op_num_threads = 1
                so.inter_op_num_threads = 1
                _state["session"] = ort.InferenceSession(str(p), so, providers=["CPUExecutionProvider"])
                _state["meta"] = json.loads(meta_p.read_text(encoding="utf-8"))
        return _state["session"], _state["meta"]


def predict(crops: Sequence[np.ndarray]) -> List[Tuple[str, float]]:
    sess, _ = load()
    if sess is None or not crops:
        return []
    out: List[Tuple[str, float]] = []
    prepped = [prep(c) for c in crops]
    order = sorted(range(len(prepped)), key=lambda k: prepped[k].shape[1])
    res: Dict[int, Tuple[str, float]] = {}
    for s in range(0, len(order), 64):
        idx = order[s:s + 64]
        x, widths = batch([prepped[k] for k in idx])
        logp = sess.run(None, {"image": x})[0]          # [N, T, C]
        for j, k in enumerate(idx):
            t = max(1, int(np.ceil(widths[j] / 4)))
            res[k] = ctc_decode(logp[j, :t])
    return [res[k] for k in range(len(prepped))]


def norm(kind: str, v: str) -> str:
    v = (v or "").strip()
    if kind == "gender":
        return v.lower()
    return v.replace(" ", "")


def veto_reason(kind: str, cell: Dict[str, Any]) -> str:
    """Why a confirmed cell must go back to yellow, or "" (model agrees, is unsure, or is not installed)."""
    m = cell.get("model")
    _, meta = load()
    if not m or not meta or not cell.get("resolved") or cell.get("how") == "human edit":
        return ""
    thr = (meta.get("thresholds") or {}).get(kind)
    if thr is None or m["conf"] < thr:
        return ""
    if norm(kind, m["text"]) == norm(kind, cell.get("value", "")):
        return ""
    return f"Trained model reads {m['text']!r} (confidence {m['conf']:.3f}); both OCR engines read {cell.get('value', '')!r}"


def attach(card: Dict[str, Any], crops_by_kind: Dict[str, List[np.ndarray]]) -> None:
    """
    Worker side, after the engines' reads are final: save crops for training if asked, and run the model as a veto
    on confirmed cells. Only single-part fields are used (a wrapped house number is two crops).
    """
    items = [(k, cs[0]) for k, cs in crops_by_kind.items() if k in KINDS and len(cs) == 1 and cs[0] is not None
             and cs[0].size > 0]
    save_dir = os.getenv("PDF2XL_SAVE_FIELD_CROPS")
    if save_dir:
        import cv2

        d = Path(save_dir)
        d.mkdir(parents=True, exist_ok=True)
        for k, img in items:
            cv2.imwrite(str(d / f"p{card['page']:03d}_c{card['card_index']:02d}_{k}.png"), img)
    preds = predict([img for _, img in items])
    for (k, _), (text, conf) in zip(items, preds):
        cell = card["cells"][k]
        cell["model"] = {"text": text, "conf": round(conf, 4)}
        why = veto_reason(k, cell)
        if why:
            cell.update(resolved=False, reason=why, how=(cell.get("how") or "") + " | vetoed by trained model")

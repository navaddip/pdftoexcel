"""Train the field reader used as a veto (src/engine/fieldnet.py) by backpropagation.

Data: folders made by tools/collect_fieldnet.py (run_log.json + field_crops/p<page>_c<card>_<kind>.png).
Labels: values the engine accepted (two agreeing reads or a single clean read) and human edits. Whole rolls are held out for validation, so the
threshold is measured on rolls the network never saw.

Model: CRNN = 5 conv blocks (BatchNorm, ReLU, pooling) -> BiLSTM -> linear, trained with CTC loss and AdamW
(gradients by backpropagation through the whole network). Exported to ONNX for onnxruntime.

Veto threshold per field: the lowest confidence at which, on the held-out rolls, the model disagrees with a
confirmed value for at most MAX_FALSE_VETO of the cells (a disagreement there is a false alarm or an engine error;
both are rare by design). A field whose target cannot be met gets no veto.

usage: python tools/train_fieldnet.py DATA_DIR --val STEM [STEM ...] [--epochs 20] [--out models/fieldnet.onnx]
"""

import argparse
import json
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.engine import fieldnet as FN  # noqa: E402

COL = {"serial": "Serial No", "age": "Age", "gender": "Gender", "house": "House No"}
MAX_FALSE_VETO = 0.002          # at most 0.2 % of confirmed cells may be sent back to yellow by the model
MIN_ACCURACY = 0.97             # a field gets a veto only if the model reads >= 97 % of held-out values exactly


def accepted(cell):
    """A value the engine accepted (two agreeing reads, or the single-clean-read rule) and the model did not veto."""
    return bool(cell.get("resolved") and cell.get("value") and "vetoed" not in cell.get("how", ""))


def load_roll(d: Path):
    log = json.loads((d / "run_log.json").read_text(encoding="utf-8"))
    out = []
    for c in log["cards"]:
        for k in FN.KINDS:
            p = d / "field_crops" / f"p{c['page']:03d}_c{c['card_index']:02d}_{k}.png"
            if not p.exists():
                continue
            cell = c["cells"][k]
            human = (c.get("human_edits") or {}).get(COL[k])
            if human and human.get("mark", "value") == "value":
                label = human["value"]
            elif accepted(cell):
                label = cell["value"]
            else:
                continue
            if not label or any(ch not in FN.ALPHABET for ch in label):
                continue
            out.append((str(p), k, label))
    return out


class CRNN(nn.Module):
    def __init__(self, n_class):
        super().__init__()

        def blk(i, o, pool):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True), nn.MaxPool2d(pool))

        self.cnn = nn.Sequential(blk(1, 32, (2, 2)), blk(32, 64, (2, 2)), blk(64, 128, (2, 1)), blk(128, 128, (2, 1)),
                                 blk(128, 192, (2, 1)))                        # H 32 -> 1, W -> W/4
        self.rnn = nn.LSTM(192, 128, num_layers=1, bidirectional=True, batch_first=True)
        self.fc = nn.Linear(256, n_class)

    def forward(self, x):                                      # x [N, 1, 32, W]
        f = self.cnn(x).squeeze(2).permute(0, 2, 1)            # [N, T, 192]
        f, _ = self.rnn(f)
        return self.fc(f).log_softmax(-1)                      # [N, T, C]


def augment(img):
    h, w = img.shape
    if random.random() < 0.5:                                   # slight scale / shift
        s = random.uniform(0.9, 1.1)
        m = np.float32([[s, 0, random.uniform(-2, 2)], [0, s, random.uniform(-1.5, 1.5)]])
        img = cv2.warpAffine(img, m, (w, h), borderValue=255)
    if random.random() < 0.3:
        img = cv2.GaussianBlur(img, (3, 3), random.uniform(0.3, 0.9))
    if random.random() < 0.3:                                   # lighter / darker ink
        g = random.uniform(0.7, 1.4)
        img = np.clip(255 * (img / 255.0) ** g, 0, 255).astype(np.uint8)
    return img


def encode(label):
    return [FN.ALPHABET.index(ch) + 1 for ch in label]


def make_batch(items, train):
    imgs, tg, lens = [], [], []
    for p, _, label in items:
        g = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        if train:
            g = augment(g)
        imgs.append(FN.prep(g))
        e = encode(label)
        tg.extend(e)
        lens.append(len(e))
    x, widths = FN.batch(imgs)
    return torch.from_numpy(x), torch.tensor(tg), torch.tensor(lens), [max(1, int(np.ceil(w / 4))) for w in widths]


def evaluate(model, items):
    model.eval()
    res = []
    with torch.no_grad():
        items = sorted(items, key=lambda t: cv2.imread(t[0], cv2.IMREAD_GRAYSCALE).shape[1])
        for s in range(0, len(items), 128):
            chunk = items[s:s + 128]
            x, _, _, tl = make_batch(chunk, False)
            logp = model(x).numpy()
            for j, (p, k, label) in enumerate(chunk):
                text, conf = FN.ctc_decode(logp[j, :tl[j]])
                res.append((k, label, text, conf, p))
    return res


def choose_thresholds(res):
    out, report = {}, {}
    for k in FN.KINDS:
        r = [x for x in res if x[0] == k]
        if not r:
            continue
        n = len(r)
        acc = sum(FN.norm(k, t) == FN.norm(k, l) for _, l, t, _, _ in r) / n
        best = None
        candidates = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99, 0.995, 0.999] if acc >= MIN_ACCURACY else []
        for thr in candidates:
            false_veto = sum(1 for _, l, t, c, _ in r if c >= thr and FN.norm(k, t) != FN.norm(k, l)) / n
            if false_veto <= MAX_FALSE_VETO:
                best = thr
                break
        out[k] = best
        fv = (sum(1 for _, l, t, c, _ in r if best is not None and c >= best and FN.norm(k, t) != FN.norm(k, l)))
        report[k] = {"val_cells": n, "exact_accuracy": round(acc, 4), "threshold": best, "would_veto_on_val": fv,
                     "coverage_at_threshold": round(sum(1 for x in r if best is not None and x[3] >= best) / n, 4)}
    return out, report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--val", nargs="+", required=True, help="roll folder names (or number prefixes) held out for validation")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--out", default=str(FN.MODEL_DIR / "fieldnet.onnx"))
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    torch.set_num_threads(max(1, (torch.get_num_threads())))

    rolls = sorted(d for d in Path(a.data).iterdir() if (d / "run_log.json").exists())
    is_val = lambda d: any(d.name == v or d.name.split(" ")[0] == v for v in a.val)
    train = [s for d in rolls if not is_val(d) for s in load_roll(d)]
    val = [s for d in rolls if is_val(d) for s in load_roll(d)]
    print(f"train rolls {sum(not is_val(d) for d in rolls)} ({len(train)} crops), val rolls {sum(is_val(d) for d in rolls)} ({len(val)} crops)")
    for k in FN.KINDS:
        print(f"  {k}: train {sum(1 for s in train if s[1] == k)}  val {sum(1 for s in val if s[1] == k)}")

    model = CRNN(len(FN.ALPHABET) + 1)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    steps = a.epochs * ((len(train) + 63) // 64)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=steps)
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    t0 = time.time()
    for ep in range(a.epochs):
        model.train()
        random.shuffle(train)
        # similar widths in one batch (less padding)
        chunks = [train[i:i + 64] for i in range(0, len(train), 64)]
        tot = 0.0
        for ch in chunks:
            x, tg, lens, tl = make_batch(ch, True)
            logp = model(x)                                    # [N, T, C]
            loss = ctc(logp.permute(1, 0, 2), tg, torch.tensor(tl), lens)
            opt.zero_grad()
            loss.backward()                                    # backpropagation
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            tot += loss.item() * len(ch)
        res = evaluate(model, val)
        acc = sum(FN.norm(k, t) == FN.norm(k, l) for k, l, t, _, _ in res) / max(1, len(res))
        print(f"epoch {ep + 1}/{a.epochs} loss {tot / len(train):.4f} val exact {acc:.4f} ({time.time() - t0:.0f}s)", flush=True)

    res = evaluate(model, val)
    thresholds, report = choose_thresholds(res)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    model.eval()
    dummy = torch.ones(2, 1, FN.HEIGHT, 96)
    torch.onnx.export(model, dummy, str(out), input_names=["image"], output_names=["logp"], opset_version=17,
                      dynamic_axes={"image": {0: "n", 3: "w"}, "logp": {0: "n", 1: "t"}}, dynamo=False)
    meta = {"alphabet": FN.ALPHABET, "height": FN.HEIGHT, "thresholds": thresholds, "validation": report,
            "max_false_veto": MAX_FALSE_VETO, "min_accuracy": MIN_ACCURACY, "train_rolls": [d.name for d in rolls if not is_val(d)],
            "val_rolls": [d.name for d in rolls if is_val(d)], "train_crops": len(train), "val_crops": len(val),
            "epochs": a.epochs, "trained_at": time.strftime("%Y-%m-%d %H:%M")}
    out.with_suffix(".json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    # the ONNX file must give the same answers as the network it came from
    FN._state.update(loaded=False, session=None, meta=None)
    import os
    os.environ["PDF2XL_FIELD_MODEL"] = str(out)
    sample = val[:200]
    onnx_pred = FN.predict([cv2.imread(p, cv2.IMREAD_GRAYSCALE) for p, _, _ in sample])
    torch_pred = {p: t for _, _, t, _, p in evaluate(model, sample)}
    same = sum(onnx_pred[i][0] == torch_pred[sample[i][0]] for i in range(len(sample)))
    print(f"ONNX check: {same}/{len(sample)} identical to PyTorch")
    print(json.dumps(report, indent=1))
    # disagreements on held-out rolls, for a person to look at (paths only, no values printed)
    dis = [(k, p, c) for k, l, t, c, p in res if FN.norm(k, t) != FN.norm(k, l)]
    (out.parent / "fieldnet_val_disagreements.json").write_text(
        json.dumps([{"kind": k, "crop": p, "conf": round(c, 4)} for k, p, c in sorted(dis, key=lambda x: -x[2])], indent=1),
        encoding="utf-8")
    print(f"{len(dis)} held-out disagreements listed in {out.parent / 'fieldnet_val_disagreements.json'}")


if __name__ == "__main__":
    main()

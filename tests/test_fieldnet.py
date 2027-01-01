"""Trained field reader plumbing (synthetic data only; no trained model is needed)."""

from unittest import mock

import numpy as np

from src.engine import fieldnet as FN


def _logp(seq, t=12):
    """Log-probabilities whose greedy CTC decode is `seq` (class 0 = blank)."""
    c = len(FN.ALPHABET) + 1
    p = np.full((t, c), 1e-4)
    frames = []
    for ch in seq:
        frames += [FN.ALPHABET.index(ch) + 1, 0]
    frames += [0] * (t - len(frames))
    for i, k in enumerate(frames[:t]):
        p[i, k] = 1.0
    p /= p.sum(1, keepdims=True)
    return np.log(p)


def test_ctc_decode_collapses_repeats_and_blanks():
    text, conf = FN.ctc_decode(_logp("4-11"))
    assert text == "4-11" and 0.9 < conf <= 1.0


def test_prep_keeps_height_and_aspect():
    img = np.full((20, 60), 255, np.uint8)
    img[5:15, 10:50] = 0
    out = FN.prep(img)
    assert out.shape == (FN.HEIGHT, 96) and out.dtype == np.float32 and out.min() >= 0 and out.max() <= 1
    x, widths = FN.batch([out, FN.prep(np.zeros((10, 10), np.uint8))])
    assert x.shape[0] == 2 and x.shape[1] == 1 and x.shape[3] % 4 == 0 and widths[0] == 96


META = {"thresholds": {"age": 0.9, "house": 0.95, "serial": None}}


def _cell(value, resolved=True, how="2 reads agree"):
    return {"value": value, "resolved": resolved, "how": how, "reason": "", "reads": []}


def test_veto_only_blocks_confident_disagreement():
    with mock.patch.object(FN, "load", return_value=(object(), META)):
        c = _cell("45"); c["model"] = {"text": "46", "conf": 0.97}
        assert "Trained model reads '46'" in FN.veto_reason("age", c)
        c["model"]["conf"] = 0.5                              # unsure: no veto
        assert FN.veto_reason("age", c) == ""
        c = _cell("45"); c["model"] = {"text": "45", "conf": 0.99}
        assert FN.veto_reason("age", c) == ""                # agrees
        c = _cell("12"); c["model"] = {"text": "13", "conf": 0.999}
        assert FN.veto_reason("serial", c) == ""             # no threshold for this field: never vetoes
        c = _cell("45", how="human edit"); c["model"] = {"text": "46", "conf": 0.99}
        assert FN.veto_reason("age", c) == ""                # a human edit is never touched
        c = _cell("45", resolved=False); c["model"] = {"text": "46", "conf": 0.99}
        assert FN.veto_reason("age", c) == ""                # already yellow


def test_no_model_means_no_change(tmp_path, monkeypatch):
    monkeypatch.setenv("PDF2XL_FIELD_MODEL", str(tmp_path / "none.onnx"))
    FN._state.update(loaded=False, session=None, meta=None)
    card = {"page": 3, "card_index": 1, "cells": {"age": _cell("45")}}
    FN.attach(card, {"age": [np.full((20, 30), 255, np.uint8)]})
    assert card["cells"]["age"]["resolved"] and "model" not in card["cells"]["age"]
    FN._state.update(loaded=False, session=None, meta=None)


def test_attach_vetoes_and_saves_training_crops(tmp_path, monkeypatch):
    monkeypatch.setenv("PDF2XL_SAVE_FIELD_CROPS", str(tmp_path / "crops"))
    card = {"page": 3, "card_index": 7, "cells": {"age": _cell("45"), "house": _cell("1-1")}}
    with mock.patch.object(FN, "load", return_value=(object(), META)), \
            mock.patch.object(FN, "predict", return_value=[("46", 0.98), ("1-1", 0.99)]):
        FN.attach(card, {"age": [np.zeros((20, 30), np.uint8)], "house": [np.zeros((20, 40), np.uint8)],
                         "gender": [np.zeros((20, 40), np.uint8), np.zeros((20, 40), np.uint8)]})   # 2 parts: skipped
    assert not card["cells"]["age"]["resolved"] and "vetoed by trained model" in card["cells"]["age"]["how"]
    assert card["cells"]["house"]["resolved"] and card["cells"]["house"]["model"]["text"] == "1-1"
    assert sorted(p.name for p in (tmp_path / "crops").iterdir()) == ["p003_c07_age.png", "p003_c07_house.png"]

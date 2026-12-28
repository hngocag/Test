"""Inference for complete weeks, using the exported K17 and K18 weights."""
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent


@lru_cache(maxsize=1)
def parameters():
    with np.load(ROOT / "data/recurrent.npz", allow_pickle=False) as archive:
        return dict(archive)


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def predict(x, run, params):
    def weight(name):
        return params[run + "_" + name]

    h = np.zeros(weight("head.weight").shape[1], dtype=np.float32)
    c = np.zeros_like(h)
    states = []
    for step in x:
        a = weight("cell.weight_ih") @ step + weight("cell.bias_ih")
        b = weight("cell.weight_hh") @ h + weight("cell.bias_hh")
        if "SQ01" in run:
            i, f, g, o = np.split(a + b, 4)
            c = sigmoid(f) * c + sigmoid(i) * np.tanh(g)
            h = sigmoid(o) * np.tanh(c)
        else:
            ar, az, an = np.split(a, 3)
            br, bz, bn = np.split(b, 3)
            z = sigmoid(az + bz)
            h = (1 - z) * np.tanh(an + sigmoid(ar + br) * bn) + z * h
        states.append(h)
    if "IMP01" in run:
        logits = np.stack(states) @ weight("scorer.weight")[0]
        weights = np.exp(logits - logits.max())
        h = (weights / weights.sum()) @ np.stack(states)
    return float(sigmoid(weight("head.weight") @ h + weight("head.bias"))[0])


def sequence_scores(frame):
    """Call after scoring.score has validated the weekly counts."""
    w = len(frame)
    params = parameters()
    clicks, records, days, subs = frame[[
        "vle_clicks", "vle_records", "vle_active_days", "assessment_submissions"
    ]].to_numpy(dtype=float).T
    x = np.column_stack([np.full(w, 7), clicks, records, days, subs, clicks/7, subs/7])
    x = x.astype(np.float32).astype(float)
    x[:, [0, 3]] /= 7
    cols = [1, 2, 4, 5, 6]
    x[:, cols] = (np.log1p(x[:, cols]) - params[f"w{w}_mean"]) / params[f"w{w}_scale"]
    runs = pd.read_csv(ROOT / "confusion.csv")
    selected = runs[runs.run_id.str.startswith((f"C_W{w}_SQ", f"C_W{w}_IMP01_"))]
    return {r.run_id: (predict(x.astype(np.float32), r.run_id, params), r.locked_threshold)
            for r in selected.itertuples()}

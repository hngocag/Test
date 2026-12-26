from math import tanh
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent


def read(name):
    return pd.read_csv(ROOT / "data" / f"{name}.csv")


def score(frame):
    """LR-B, protocol C. Each row represents seven observable days."""
    w = len(frame)
    if w not in (4, 8) or frame.isna().any().any() or (frame < 0).any().any() or (frame % 1 != 0).any().any():
        raise ValueError("Nhập đủ số nguyên không âm cho từng tuần.")
    clicks, records, active, submissions = (frame[c] for c in [
        "vle_clicks", "vle_records", "vle_active_days", "assessment_submissions"
    ])
    if ((active > 7) | (active > records) | (records > clicks) | ((active == 0) != (clicks == 0))).any():
        raise ValueError("Cần 0–7 ngày hoạt động, số ngày ≤ số bản ghi ≤ lượt nhấp. Nếu không hoạt động, cả ba phải bằng 0.")
    features = pd.Series({
        "total_valid_days": 7*w, "total_valid_weeks": w,
        "total_vle_clicks": clicks.sum(), "total_vle_records": records.sum(),
        "total_vle_active_days": active.sum(), "total_assessment_submissions": submissions.sum(),
        "pooled_clicks_per_valid_day": clicks.mean()/7,
        "pooled_submissions_per_valid_day": submissions.mean()/7,
        "std_weekly_click_rate": clicks.std(ddof=0)/7,
        "std_weekly_submission_rate": submissions.std(ddof=0)/7,
    })
    params = pd.read_csv(ROOT / "coefficients.csv").merge(
        read("scaler"), on=["feature_name", "horizon"], validate="1:1"
    ).query("horizon == @w").set_index("feature_name")
    impact = ((features - params.center) / params.scale) * params.coefficient
    logit = params.intercept.iloc[0] + impact.sum()
    return (1 + tanh(logit / 2)) / 2, impact

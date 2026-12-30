"""Display and session helpers with no model loading."""

from dataclasses import asdict
import math

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from app.config import DEFAULT_MODELS

MODEL_LABELS = {
    "C_W4_B_BL01_03": "Logistic Regression · đối chứng B",
    DEFAULT_MODELS[4]: "GRU H16 · mô hình chính",
    "C_W4_IMP01_SQ02_H16_S42": "Attention GRU · cải tiến",
    "C_W8_A_BL03_02": "Random Forest · đối chứng A",
    DEFAULT_MODELS[8]: "LSTM H32 · mô hình chính",
    "C_W8_IMP01_SQ01_H32_S42": "Attention LSTM · cải tiến",
}
EXPORT = ["Mã demo", "Mốc", "run_id", "Điểm dự báo", "Ngưỡng", "Cảnh báo", "Ưu tiên"]


def select_model(registry, prefix):
    horizon = st.radio("Mốc dự báo", (4, 8), format_func=lambda v: f"Tuần {v}",
                       horizontal=True, key=f"{prefix}_horizon")
    models = [rid for rid, spec in registry.models.items() if spec.horizon == horizon]
    run = st.selectbox("Mô hình", models, index=models.index(DEFAULT_MODELS[horizon]),
                       format_func=MODEL_LABELS.__getitem__, key=f"{prefix}_model_{horizon}")
    return horizon, run


def prediction_state(prefix, key, button, score):
    slot = f"{prefix}_result"
    cached = st.session_state.get(slot)
    if cached is not None and cached[0] != key:
        st.session_state.pop(slot, None)
    if st.button(button, key=f"{prefix}_predict", type="primary"):
        st.session_state.pop(slot, None)
        st.session_state[slot] = (key, score())
    cached = st.session_state.get(slot)
    return None if cached is None else cached[1]


def rank_results(predictions, ration):
    if ration not in (0.1, 0.2):
        raise ValueError("Ngân sách ưu tiên không hợp lệ.")
    ordered = sorted(predictions, key=lambda p: p.demo_id)
    ranks = np.empty(len(ordered), dtype=np.int64)
    ranks[np.random.default_rng(42).permutation(len(ordered))] = np.arange(len(ordered))
    scores = np.array([p.risk_probability for p in ordered])
    indices = np.lexsort((ranks, -scores))
    k = math.ceil(ration * len(ordered))
    return [ordered[i] for i in indices], k


def public_table(predictions, k):
    rows = []
    for i, p in enumerate(predictions):
        rows.append({
            "Mã demo": p.demo_id, "Mốc": p.horizon, "run_id": p.run_id,
            "Điểm dự báo": p.risk_probability, "Ngưỡng": p.threshold_exact,
            "Cảnh báo": "Có cảnh báo" if p.alert else "Chưa cảnh báo",
            "Ưu tiên": "Có" if i < k else "Không",
        })
    return pd.DataFrame(rows, columns=EXPORT)


def export_csv(table):
    return table.loc[:, EXPORT].to_csv(index=False, lineterminator="\r\n").encode("utf-8-sig")


def behavior(data, registry, horizon, demo_id):
    x, mask = data.inputs(registry.get(DEFAULT_MODELS[horizon], horizon), [demo_id])
    weeks = pd.DataFrame({"Tuần": range(1, horizon + 1), "Có quan sát": mask[0],
                          "Lượt click": x[0, :, 1], "Ngày hoạt động": x[0, :, 3],
                          "Bài nộp": x[0, :, 4]})
    observed = weeks.loc[weeks["Có quan sát"]]
    long = observed.melt(id_vars="Tuần", value_vars=["Lượt click", "Ngày hoạt động", "Bài nộp"],
                         var_name="Chỉ số", value_name="Số lượng")
    chart = alt.Chart(long).mark_bar(color="#087f75").encode(
        x=alt.X("Tuần:O", scale=alt.Scale(domain=list(range(1, horizon + 1)))),
        y="Số lượng:Q", tooltip=["Tuần:O", "Chỉ số:N", "Số lượng:Q"],
    ).properties(height=120).facet(row="Chỉ số:N").resolve_scale(y="independent")
    st.altair_chart(chart, width="stretch")
    missing = weeks.loc[~weeks["Có quan sát"], "Tuần"].tolist()
    if missing:
        st.caption("Tuần chưa có ngày quan sát hợp lệ: " + ", ".join(map(str, missing)))
    st.caption("Giá trị 0 chỉ mô tả tuần có quan sát nhưng không ghi nhận hoạt động tương ứng.")

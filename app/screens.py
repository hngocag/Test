"""Vietnamese Streamlit screens for the approved local demo."""

import altair as alt
import pandas as pd
import streamlit as st

from app.config import DEFAULT_MODELS
from app.config import METRICS
from app.presentation import (
    MODEL_LABELS, behavior, export_csv, prediction_state, public_table, rank_results, select_model,
)


def overview(registry, data, evidence, service):
    st.header("Tổng quan")
    st.write("Bản minh họa nghiên cứu trên dữ liệu OULAD lịch sử. Đơn vị dự báo là một lượt đăng ký học phần.")
    counts = evidence.split_summary().set_index("prediction_week")
    for col, horizon in zip(st.columns(2), (4, 8)):
        with col:
            with st.container(border=True):
                st.subheader(f"Tuần {horizon}")
                st.caption(f"Quan sát ngày 0–{horizon * 7 - 1} · Cutoff ngày {horizon * 7}")
                metrics = st.columns(3)
                for box, label, value in zip(
                    metrics, ("Cohort", "Test · C", "Demo"),
                    (counts.loc[horizon, "rows"], counts.loc[horizon, "test_rows"], len(data.catalog(horizon))),
                ):
                    box.metric(label, f"{value:,}".replace(",", "."))
    st.subheader("Quy trình dự báo")
    st.write("Hành vi trước cutoff → Kiểm tra đầu vào → Tiền xử lý đã khóa → Mô hình → Điểm và cảnh báo")
    st.write("Nhãn nghiên cứu: nguy cơ = Fail hoặc Withdrawn. Pass và Distinction thuộc lớp còn lại.")
    st.info("Danh sách demo dùng để minh họa và không đại diện cho toàn bộ người học.")


def individual(registry, data, evidence, service):
    st.header("Dự báo cá nhân")
    horizon, model = select_model(registry, "individual")
    alias = st.selectbox("Mã hồ sơ", sorted(data.catalog(horizon)), key=f"individual_alias_{horizon}")
    result = prediction_state("individual", (horizon, model, alias), "Dự báo",
                              lambda: service.predict_one(model, horizon, alias))
    if result is None:
        return
    with st.container(border=True):
        st.subheader("Có cảnh báo" if result.alert else "Chưa cảnh báo")
        st.write(f"{result.demo_id} · Tuần {result.horizon} · `{result.run_id}`")
        score, threshold = st.columns(2)
        score.metric("Điểm dự báo", f"{result.risk_probability:.8f}")
        threshold.metric("Ngưỡng khóa", result.threshold_exact)
        st.caption(f"Kiểm tra đầu vào: {result.input_status} · Nguồn: {result.source}")
    st.caption("Cảnh báo dùng điểm đầy đủ theo p ≥ ngưỡng. Điểm mô hình có giới hạn về hiệu chuẩn.")
    st.subheader("Hành vi theo tuần")
    behavior(data, registry, horizon, alias)


def group(registry, data, evidence, service):
    st.header("Dự báo nhóm")
    horizon, model = select_model(registry, "group")
    pool = sorted(data.catalog(horizon))
    selected = st.multiselect("Mã hồ sơ", pool, key=f"group_aliases_{horizon}")
    st.caption(f"Đã chọn {len(selected)} trên {len(pool)} lượt thuộc danh sách minh họa ở mốc này.")
    results = prediction_state("group", (horizon, model, tuple(selected)), "Dự báo nhóm",
                               lambda: service.predict_batch(model, horizon, selected))
    if results is None:
        return
    alerts = sum(p.alert for p in results)
    for col, label, value in zip(st.columns(4), ("Đã chọn", "Hợp lệ", "Có cảnh báo", "Chưa cảnh báo"),
                                 (len(selected), len(results), alerts, len(results) - alerts)):
        col.metric(label, value)
    q = st.radio("Ngân sách ưu tiên", (0.1, 0.2), format_func=lambda v: f"Top {v:.0%}", horizontal=True)
    ranked, k = rank_results(results, q)
    st.caption(f"Ưu tiên {k}/{len(results)} lượt hợp lệ theo điểm. Đồng điểm dùng seed 42 trên thứ tự mã cố định.")
    st.caption("Ưu tiên Top-k là thứ hạng trong nhóm hiện tại. Cảnh báo dùng ngưỡng riêng của checkpoint.")
    table = public_table(ranked, k)
    st.dataframe(table, hide_index=True, width="stretch")
    st.download_button("Tải CSV ẩn danh", data=export_csv(table), file_name=f"oulad_demo_w{horizon}.csv",
                       mime="text/csv", on_click="ignore")


def explain(registry, data, evidence, service):
    st.header("Giải thích dự báo")
    horizon, model = select_model(registry, "explain")
    alias = st.selectbox("Mã hồ sơ", sorted(data.catalog(horizon)), key=f"explain_alias_{horizon}")
    st.caption("Nguồn: minh chứng XAI đã lưu từ Notebook 11. Màn hình này không chấm điểm hoặc tính lại XAI.")
    kind, frame = evidence.explanation(alias, horizon, model)
    if frame.empty:
        st.info("Chưa có giải thích đã kiểm chứng cho hồ sơ, mốc và checkpoint này.")
        return
    if kind == "logit":
        st.subheader("Đóng góp đặc trưng vào logit")
        st.altair_chart(alt.Chart(frame).mark_bar().encode(
            x=alt.X("logit_contribution:Q", title="Đóng góp vào logit"),
            y=alt.Y("feature_name:N", sort=alt.SortField("absolute_contribution_rank"), title="Đặc trưng"),
            color=alt.condition("datum.logit_contribution >= 0", alt.value("#087f75"), alt.value("#ad5334")),
            tooltip=["feature_name:N", "logit_contribution:Q"],
        ), width="stretch")
        st.caption("Đóng góp được biểu diễn trên thang logit của đúng mô hình Logistic Regression.")
    else:
        st.subheader("Độ nhạy theo tuần · Temporal Occlusion")
        plot = frame.loc[frame.delta_p.notna()]
        domain = list(range(1, horizon + 1))
        if not plot.empty:
            st.altair_chart(alt.Chart(plot).mark_line(point=True).encode(
                x=alt.X("week:O", title="Tuần", scale=alt.Scale(domain=domain)),
                y=alt.Y("delta_p:Q", title="Δp"), color=alt.Color("reference_id:N", title="Tham chiếu"),
                tooltip=["week:O", "reference_id:N", "delta_p:Q"],
            ), width="stretch")
        st.dataframe(frame.rename(columns={"week": "Tuần", "mask": "Có quan sát", "reference_id": "Tham chiếu",
                                          "reference_status": "Trạng thái", "delta_p": "Δp"}),
                     width="stretch", hide_index=True)
        st.caption("Δp = p_original − p_replaced. Đây là độ nhạy với phép thay thế, không có tính cộng.")
    st.caption("XAI và trọng số Attention không xác lập quan hệ nhân quả.")


def experiments(registry, data, evidence, service):
    st.header("Kết quả thực nghiệm")
    validation, test, hypotheses = evidence.experiments()
    partition = st.radio("Tập đánh giá", ("Validation", "Test"), horizontal=True, key="experiment_partition")
    protocol = st.radio("Giao thức", ("C", "B_v2"), horizontal=True, key="experiment_protocol")
    frame = validation if partition == "Validation" else test
    frame = frame.loc[frame.protocol.eq(protocol)].copy()
    frame["Mặc định demo"] = frame.run_id.isin(DEFAULT_MODELS.values())
    frame["AP cao nhất theo mốc"] = frame.average_precision.eq(
        frame.groupby("horizon").average_precision.transform("max")
    )
    st.dataframe(frame.rename(columns=METRICS), hide_index=True, width="stretch")
    st.caption("Mô hình mặc định được chọn theo vai trò phương pháp nghiên cứu. Recall@Top-k là chỉ số đã lưu theo tập đánh giá.")
    st.subheader("Attention và ablation · Giao thức C")
    st.write("Chênh lệch AP của cải tiến Attention chưa nhất quán giữa Validation và Test.")
    cols = ["rq", "horizon", "hypothesis", "validation_delta_ap_pp", "test_delta_ap_pp", "conclusion", "limitation"]
    st.dataframe(hypotheses[cols].rename(columns={"rq": "Câu hỏi", "horizon": "Mốc", "hypothesis": "Giả thuyết",
        "validation_delta_ap_pp": "ΔAP Validation (điểm %)", "test_delta_ap_pp": "ΔAP Test (điểm %)",
        "conclusion": "Kết luận", "limitation": "Giới hạn"}), width="stretch", hide_index=True)


def help_screen(registry, data, evidence, service):
    st.header("Hướng dẫn sử dụng")
    st.markdown(
        "1. Chọn dự báo cá nhân hoặc nhóm, mốc và mô hình.\n"
        "2. Chọn mã demo rồi bấm nút dự báo. Đọc điểm cùng ngưỡng của checkpoint.\n"
        "3. Mở phần giải thích để xem minh chứng đã lưu cho đúng ca và mô hình.\n"
        "4. Trong dự báo nhóm, chọn ngân sách Top-k và tải CSV nếu cần."
    )
    st.subheader("Cách đọc kết quả")
    st.write("Điểm bằng hoặc vượt ngưỡng sẽ tạo cảnh báo. Top 10% hoặc 20% xếp ưu tiên trong nhóm đã chọn. Hai danh sách có thể khác nhau.")
    st.caption("Mốc 4 mặc định dùng GRU, mốc 8 dùng LSTM. Chọn CASE-001 để xem ví dụ giải thích theo tuần.")
    st.subheader("Giới hạn sử dụng")
    st.write("OULAD là dữ liệu lịch sử. Danh sách demo không đại diện toàn bộ người học và chưa xác nhận "
             "triển khai dự báo tiến cứu. Điểm và cảnh báo hỗ trợ xem xét hồ sơ; giảng viên chịu trách nhiệm "
             "quyết định học vụ. XAI không mang tính nhân quả và chỉ có ở các hồ sơ đã kiểm chứng.")

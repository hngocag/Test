from pathlib import Path

import pandas as pd
import streamlit as st

st.set_page_config(page_title="OULAD · Cảnh báo sớm", layout="wide")
root = Path(__file__).parent
groups = pd.read_csv(root / "groups.csv")
runs = pd.read_csv(root / "confusion.csv").merge(
    groups[["run_id", "model_family"]].drop_duplicates(), validate="1:1"
)
runs["Recall"] = runs.TP / (runs.TP + runs.FN)
runs["Precision"] = runs.TP / (runs.TP + runs.FP)
runs["F1"] = 2 * runs.TP / (2 * runs.TP + runs.FP + runs.FN)

st.caption("OULAD   /   NOTEBOOK 11   /   TẬP KIỂM THỬ")
st.title("Cảnh báo sớm rủi ro học tập")
st.write("So sánh số lượt đăng ký có nguy cơ bị bỏ sót và số cảnh báo nhầm tại ngưỡng đã khóa.")
a, b, c = st.columns([1, 1, 3])
protocol = a.selectbox("Giao thức", ["C", "B_v2"])
week = b.selectbox("Tuần quan sát", [4, 8])
subset = runs[(runs.protocol == protocol) & (runs.horizon == week)].set_index("run_id")
labels = {key: f"{row.model_family} · {key}" for key, row in subset.iterrows()}
key = c.selectbox("Cấu hình mô hình", list(labels), index=2, format_func=labels.get)
r = subset.loc[key]
for col, (name, value) in zip(st.columns(4), [
    ("Lượt đăng ký", f"{r.n:,}"),
    ("Phát hiện nguy cơ", f"{r.Recall:.1%}"),
    ("Cảnh báo đúng", f"{r.Precision:.1%}"),
    ("Điểm F1", f"{r.F1:.3f}"),
]):
    col.metric(name, value, border=True)

st.info(f"Ở ngưỡng {r.locked_threshold:.4f}, mô hình phát hiện {r.TP:,} trong "
        f"{r.TP + r.FN:,} lượt có nguy cơ, bỏ sót **{r.FN:,}** và cảnh báo nhầm **{r.FP:,}** lượt.")
detail, compare, explain = st.tabs(["Phân tích lỗi", "So sánh mô hình", "Giải thích Logistic Regression"])
with detail:
    left, right = st.columns([2, 3], border=True)
    with left:
        st.subheader("Ma trận nhầm lẫn")
        st.dataframe(pd.DataFrame({
            "Thực tế": ["Có nguy cơ", "Không có nguy cơ"],
            "Cảnh báo": [r.TP, r.FP],
            "Không cảnh báo": [r.FN, r.TN],
        }), hide_index=True)
        st.caption("Bỏ sót là lượt có nguy cơ nhưng không được cảnh báo. Cảnh báo nhầm là trường hợp ngược lại.")
    with right:
        dimension = st.selectbox("Phân tích theo", ["Học phần", "Nộp bài", "Kết quả cuối khóa"])
        code = {"Học phần": "G05", "Nộp bài": "G02", "Kết quả cuối khóa": "G07"}[dimension]
        data = groups[(groups.run_id == key) & (groups.group_id == code) & (groups.N > 0)]
        data = data.set_index("group_name")[["FN", "FP"]]
        data.columns = ["Bỏ sót", "Cảnh báo nhầm"]
        data.index.name = dimension
        st.bar_chart(data, color=["#DF7944", "#167C80"], height=265)
        st.caption("Số lượt tuyệt đối. Quy mô các nhóm có thể khác nhau.")
with compare:
    st.subheader(f"{len(subset)} cấu hình · Tuần {week}")
    table = subset[["model_family", "Recall", "Precision", "F1", "FN", "FP"]].sort_values("F1", ascending=False)
    st.dataframe(table.round(3), column_config={"model_family": "Mô hình", "run_id": "Cấu hình"})
    st.download_button("Tải bảng CSV", table.to_csv().encode("utf-8-sig"), f"{protocol}_W{week}.csv")
with explain:
    coef = pd.read_csv(root / "coefficients.csv")
    coef = coef[coef.horizon == week].nsmallest(10, "absolute_rank")
    st.subheader("10 đặc trưng có hệ số lớn nhất theo trị tuyệt đối")
    st.caption(f"Phân tích riêng cho {coef.run_id.iloc[0]} · Chỉ thay đổi theo tuần, độc lập với cấu hình đang chọn.")
    st.bar_chart(coef, x="feature_name", y="coefficient", horizontal=True, color="#167C80")
    st.write("Khi giữ các biến khác cố định, hệ số dương làm tăng log-odds của lớp nguy cơ. Hệ số âm làm giảm log-odds. Các hệ số không chứng minh quan hệ nhân quả.")

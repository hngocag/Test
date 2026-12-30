from pathlib import Path

import pandas as pd
import streamlit as st

from scoring import read, score
from recurrent import sequence_scores

st.set_page_config(page_title="OULAD · Cảnh báo sớm", layout="wide")
if not st.sidebar.toggle("Mở bản mô phỏng nhập tay", key="manual"):
    from app.cloud import main
    main()
    st.stop()
root = Path(__file__).parent
st.caption("OULAD   /   PHÂN TÍCH HỌC TẬP")
st.title("Cảnh báo sớm nguy cơ không hoàn thành học phần")
st.caption("Mỗi dòng dự báo ứng với một lượt đăng ký. Nhóm nguy cơ gồm trượt (Fail) và rút học phần (Withdrawn).")
page = st.sidebar.radio("Khám phá", ["Dự báo thử", "Đánh giá mô hình", "Dữ liệu & kiểm chứng"])
week = st.sidebar.radio("Tuần quan sát", [4, 8], horizontal=True)
st.sidebar.caption(f"Dùng hoạt động từ ngày 0 đến hết ngày {week*7-1}. Kết quả phục vụ nghiên cứu hồi cứu.")

if page == "Dự báo thử":
    st.subheader(f"Mô phỏng tuần {week} · So sánh 4 mô hình")
    st.write("Chọn một trong 12 ca phân tích lỗi hoặc nhập tình huống mới. Nhấp đúp vào ô để sửa, sau đó nhấn Enter.")
    weekly = read("weekly")
    case = st.sidebar.selectbox("Hồ sơ minh họa", [*weekly.case_id.unique(), "Tự nhập"])
    custom = case == "Tự nhập"
    source = "CASE-001" if custom else case
    frame = weekly.query("case_id == @source and horizon == @week").set_index("observation_week").iloc[:, 2:].astype(int)
    if custom:
        frame.loc[:, :] = 0
    frame.index.name = "Tuần"
    cases = read("cases").query("case_id == @source and horizon == @week")
    lr = cases.query("role == 'LR_B'").iloc[0]
    names = ["Lượt nhấp", "Bản ghi VLE", "Ngày hoạt động", "Bài nộp"]
    left, right = st.columns([3, 2], border=True)
    with left:
        st.markdown("**Hoạt động trên hệ thống học tập (VLE)**")
        st.caption("Giả định mỗi tuần có đủ 7 ngày quan sát. Một bản ghi có thể gồm nhiều lượt nhấp.")
        if st.button("Đặt lại dữ liệu"):
            st.session_state.rev = st.session_state.get("rev", 0) + 1
        edited = st.data_editor(frame, disabled=["_index"], key=f"{case}_{week}_{st.session_state.get('rev', 0)}",
            column_config={c: st.column_config.NumberColumn(n, min_value=0, max_value=7 if i==2 else 1000000,
                           step=1, required=True) for i,(c,n) in enumerate(zip(frame.columns,names))})
    with right:
        try:
            probability, impact = score(edited)
        except ValueError as exc:
            st.warning(str(exc))
            st.stop()
        alert = probability >= lr.locked_threshold
        delta = None if custom else f"{(probability-lr.p_risk)*100:+.2f} điểm % so với gốc"
        st.metric("Điểm nguy cơ · Logistic Regression", f"{probability:.2%}", delta, delta_color="inverse")
        st.progress(float(probability))
        (st.warning if alert else st.success)("Đạt ngưỡng cảnh báo" if alert else "Dưới ngưỡng cảnh báo")
        st.caption(f"Ngưỡng đã khóa {lr.locked_threshold:.2%} · {lr.run_id}")
        st.caption("Điểm mô hình không phải kết luận chắc chắn về kết quả học tập.")
    st.subheader("Dự báo từ dữ liệu đang nhập")
    live = {lr.run_id: (probability, lr.locked_threshold), **sequence_scores(edited)}
    rows = []
    for run, (value, threshold) in live.items():
        label = "LR nhóm B" if run == lr.run_id else ("LSTM" if "SQ01" in run else "GRU")
        if "IMP01" in run:
            label += " + chú ý"
        rows.append({"Mô hình": label, "Điểm (%)": value * 100, "Ngưỡng": f"{threshold:.2%}",
                     "Quyết định": "Cảnh báo" if value >= threshold else "Dưới ngưỡng",
                     "Cấu hình": run})
    st.dataframe(pd.DataFrame(rows), hide_index=True, column_config={
        "Điểm (%)": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.2f")
    })
    st.caption("Mỗi mô hình có ngưỡng riêng. Phiên bản có chú ý dùng GRU ở tuần 4 và LSTM ở tuần 8. Các điểm được tính lại khi sửa bảng.")
    st.subheader("Yếu tố nào làm thay đổi điểm Logistic Regression?")
    st.caption("Đóng góp vào log-odds so với mức trung bình tập Train. Giá trị dương làm tăng điểm, âm làm giảm điểm. Đây là quan hệ trong mô hình, không thể hiện nhân quả.")
    impact.index.name = "Đặc trưng"
    st.bar_chart(impact.sort_values().rename("Đóng góp").to_frame(), horizontal=True, color="#167C80", height=300)
    if not custom:
        with st.expander("Đối chiếu 4 mô hình và độ nhạy theo tuần của hồ sơ gốc", expanded=True):
            st.caption("Các kết quả lưu sẵn dưới đây giữ nguyên khi sửa bảng. 12 ca được chọn để phân tích lỗi, không đại diện cho toàn bộ tập Test.")
            st.write("Kết quả thực tế của hồ sơ gốc", " · Có nguy cơ" if lr.y_true else " · Không thuộc nhóm nguy cơ")
            st.dataframe(cases[["run_id","p_risk","locked_threshold","confusion_group"]].rename(columns={
                "run_id":"Mô hình","p_risk":"Điểm","locked_threshold":"Ngưỡng","confusion_group":"Kết quả"
            }).replace({"TP":"Cảnh báo đúng","FP":"Cảnh báo nhầm","FN":"Bỏ sót","TN":"Không cảnh báo đúng"}), hide_index=True)
            fx = read("effects").query("case_id == @case and horizon == @week")
            parent = "GRU" if week == 4 else "LSTM"
            chart = fx.pivot(index="week", columns="role", values="delta_p").rename(columns={"Parent":parent})
            chart.index.name = "Tuần"
            st.bar_chart(chart*100, stack=False, y_label="Chênh lệch (điểm %)", height=240)
            st.caption("Điểm gốc trừ điểm sau khi thay riêng từng tuần bằng mẫu tham chiếu REF01 từ Train. IMP01 là phiên bản thêm cơ chế chú ý theo thời gian.")
    st.stop()

protocol = st.sidebar.selectbox("Giao thức", ["C", "B_v2"])
st.sidebar.caption("C chia theo kỳ học và kiểm soát trùng sinh viên. B_v2 chia theo nhóm sinh viên.")
if page == "Dữ liệu & kiểm chứng":
    st.subheader("Từ đăng ký đến tập kiểm thử")
    splits = read("splits").query("protocol == @protocol and prediction_week == @week")
    results = read("results").set_index("final_result")
    a,b,c = st.columns(3)
    a.metric("Đăng ký ban đầu", f"{results.record_count.sum():,}", border=True)
    b.metric("Sau chia tập", f"{splits.enrollments.sum():,}", border=True)
    c.metric("Số lượt có nguy cơ", f"{splits.target_1.sum():,}", border=True)
    left,right = st.columns(2,border=True)
    with left:
        st.write("**Kết quả ban đầu · toàn bộ OULAD**")
        st.bar_chart(results.rename(columns={"record_count":"Số lượt"}), color="#167C80",height=250)
    with right:
        st.write(f"**Phân tập {protocol} · tuần {week}**")
        st.dataframe(splits.set_index("split")[["enrollments","target_1"]].rename(columns={"enrollments":"Đăng ký","target_1":"Nguy cơ"}))
        st.caption("Mỗi mốc có tập đủ điều kiện riêng. Không suy ra tiến bộ cá nhân từ chênh lệch giữa hai mốc.")
    st.subheader("Quy trình thực nghiệm")
    st.markdown("""
- **01–03** · Kiểm tra 10.655.280 bản ghi VLE, xác định nhãn và giới hạn cửa sổ quan sát.
- **04–06** · Xây dựng 28 đặc trưng tổng hợp nhóm A và chuỗi theo tuần. Nhóm B tổng hợp chuỗi thành 10 biến. Tách Train, Validation và Test theo sinh viên.
- **07–09** · Huấn luyện Dummy, LR, cây quyết định, rừng ngẫu nhiên, LSTM và GRU. Thử nghiệm cơ chế chú ý và loại bỏ thành phần trên giao thức C.
- **10–11** · Đánh giá bằng Average Precision, phân tích lỗi và giải thích điểm theo đặc trưng hoặc tuần.
""")
    checks = read("checks")
    checks = checks[checks.run_id.str.startswith(f"C_W{week}_")]
    st.subheader("12 · Kiểm chứng tái lập")
    st.caption(f"Kết quả đã lưu cho giao thức C, tuần {week}. Mỗi mô hình được chạy lại trên 32 mẫu trong môi trường độc lập.")
    st.dataframe(checks.rename(columns={"run_id":"Cấu hình","n":"Mẫu","decisions_matched":"Quyết định khớp","max_probability_abs_error":"Sai số tối đa"}),hide_index=True,column_config={"Sai số tối đa":st.column_config.NumberColumn(format="%.2e")})
    st.stop()

groups = pd.read_csv(root / "groups.csv")
runs = pd.read_csv(root / "confusion.csv").merge(
    groups[["run_id", "model_family"]].drop_duplicates(), validate="1:1"
)
runs["Recall"] = runs.TP / (runs.TP + runs.FN)
runs["Precision"] = runs.TP / (runs.TP + runs.FP)
runs["F1"] = 2 * runs.TP / (2 * runs.TP + runs.FP + runs.FN)

runs = runs.merge(read("metrics")[["run_id","average_precision","roc_auc","delta_ap_pp","parent_run_id"]], validate="1:1")
st.subheader(f"Kết quả Test · {protocol} · Tuần {week}")
subset = runs[(runs.protocol == protocol) & (runs.horizon == week)].set_index("run_id")
labels = {key: f"{row.model_family} · {key}" for key, row in subset.iterrows()}
key = st.selectbox("Cấu hình mô hình", list(labels), index=2, format_func=labels.get)
r = subset.loc[key]
for col, (name, value) in zip(st.columns(5), [
    ("Lượt đăng ký", f"{r.n:,}"),
    ("Average Precision", f"{r.average_precision:.3f}"),
    ("Phát hiện nguy cơ", f"{r.Recall:.1%}"),
    ("Cảnh báo đúng", f"{r.Precision:.1%}"),
    ("Điểm F1", f"{r.F1:.3f}"),
]):
    col.metric(name, value, border=True)

st.info(f"Ở ngưỡng {r.locked_threshold:.4f}, mô hình phát hiện {r.TP:,} trong "
        f"{r.TP + r.FN:,} lượt có nguy cơ, bỏ sót **{r.FN:,}** và cảnh báo nhầm **{r.FP:,}** lượt.")
compare, detail, budget, explain = st.tabs(["So sánh mô hình", "Phân tích lỗi", "Ngân sách cảnh báo", "Hệ số LR"])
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
        dimension = st.selectbox("Phân tích theo", ["Học phần", "Nộp bài", "Kết quả cuối khóa", "Hoạt động VLE", "Xu hướng", "Thời gian quan sát"])
        code = {"Học phần": "G05", "Nộp bài": "G02", "Kết quả cuối khóa": "G07", "Hoạt động VLE":"G01", "Xu hướng":"G03", "Thời gian quan sát":"G04"}[dimension]
        data = groups[(groups.run_id == key) & (groups.group_id == code) & (groups.N > 0)]
        data = data.set_index("group_name")[["FN", "FP"]]
        data.columns = ["Bỏ sót", "Cảnh báo nhầm"]
        data.index.name = dimension
        st.bar_chart(data, color=["#DF7944", "#167C80"], height=265)
        st.caption("Số lượt tuyệt đối. Quy mô các nhóm có thể khác nhau.")
with compare:
    st.subheader(f"{len(subset)} cấu hình · Tuần {week}")
    st.caption("Xếp theo Average Precision (AP), chỉ số chính của Notebook 10. F1, Precision và Recall dùng ngưỡng riêng đã khóa trên Validation.")
    table = subset[["model_family","average_precision","roc_auc","Recall","Precision","F1","FN","FP"]].rename(columns={"average_precision":"AP","roc_auc":"ROC AUC"}).sort_values("AP", ascending=False)
    st.bar_chart(table[["AP"]], horizontal=True, color="#167C80", sort="-AP", height=360)
    if protocol == "C":
        with st.expander("Cải tiến và ablation · Notebook 09"):
            variants = subset.dropna(subset=["parent_run_id"])
            st.caption("Chênh lệch AP tính bằng điểm phần trăm so với mô hình cha. IMP01 bổ sung chú ý theo thời gian, IMP02 là đối chứng gộp chuỗi.")
            st.dataframe(variants[["parent_run_id","delta_ap_pp"]].rename(columns={"parent_run_id":"Mô hình cha","delta_ap_pp":"Chênh lệch AP"}))
    st.dataframe(table.round(3), column_config={"model_family": "Mô hình", "run_id": "Cấu hình"})
    st.download_button("Tải bảng CSV", table.to_csv().encode("utf-8-sig"), f"{protocol}_W{week}.csv")
with budget:
    percent = st.radio("Tỷ lệ có thể hỗ trợ (%)", [10,20], horizontal=True)
    chosen = read("alert_budget").query("run_id == @key and percent == @percent").iloc[0]
    st.write(f"Nếu ưu tiên {int(chosen.k):,} lượt có điểm cao nhất, nhóm hỗ trợ sẽ tiếp cận **{int(chosen.tp):,} lượt có nguy cơ** ({chosen.recall:.1%} tổng số lượt có nguy cơ).")
    st.caption("Cách xếp hạng này sử dụng ngân sách cố định, độc lập với ngưỡng cảnh báo phía trên.")
    a,b,c = st.columns(3)
    a.metric("Tỷ lệ đúng trong nhóm",f"{chosen.precision:.1%}")
    b.metric("Cảnh báo nhầm",f"{int(chosen.fp):,}")
    c.metric("Bỏ sót",f"{int(chosen.fn):,}")
with explain:
    coef = pd.read_csv(root / "coefficients.csv")
    coef = coef[coef.horizon == week].nsmallest(10, "absolute_rank")
    st.subheader("10 đặc trưng có hệ số lớn nhất theo trị tuyệt đối")
    st.caption(f"Phân tích riêng cho {coef.run_id.iloc[0]} · Chỉ thay đổi theo tuần, độc lập với cấu hình đang chọn.")
    st.bar_chart(coef, x="feature_name", y="coefficient", horizontal=True, color="#167C80")
    st.write("Khi giữ các biến khác cố định, hệ số dương làm tăng log-odds của lớp nguy cơ. Hệ số âm làm giảm log-odds. Các hệ số không chứng minh quan hệ nhân quả.")




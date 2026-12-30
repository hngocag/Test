# OULAD · Cảnh báo sớm nguy cơ không hoàn thành học phần

Ứng dụng Streamlit tiếng Việt dựa trên 12 notebook GD01. Chạy từ thư mục dự án với Python 3.11.

    python -m pip install -r requirements.txt
    python -m streamlit run app.py

Trên Streamlit Community Cloud, chọn nhánh main và tệp app.py.

## Bản Cloud

Mở [ứng dụng OULAD](https://test676444252.streamlit.app/) và chọn một trong sáu màn hình. Chọn Dự báo cá nhân, tuần 4, CASE-001 và nhấn Dự báo. Trong Dự báo nhóm, chọn nhiều mã để xếp hạng Top 10% hoặc 20% và tải CSV.

Mỗi mốc có 44 hồ sơ minh họa. Tuần 4 dùng LR-B, GRU và GRU có chú ý. Tuần 8 dùng RF-A, LSTM và LSTM có chú ý. Bản Cloud tính trực tiếp bằng NumPy với tham số và đầu vào đã xử lý trong data/cloud và data/recurrent.npz. Dữ liệu nguồn, bảng ánh xạ mã sinh viên và checkpoint gốc được giữ ở dự án cục bộ.

## Demo trong một phút

Bật **Mở bản mô phỏng nhập tay** ở thanh bên để sử dụng các thao tác sau.

1. Mở **Dự báo thử**, chọn CASE-001. Điểm LR-B là 4,70% tại tuần 4 và 52,22% tại tuần 8. Xem ngưỡng riêng của từng mốc.
2. Chỉnh số bài nộp của một tuần và nhấn Enter. Điểm và đóng góp logit được tính lại. Chọn **Đặt lại dữ liệu** để trở về hồ sơ gốc.
3. Mở **Đánh giá mô hình** để xem 44 cấu hình qua hai giao thức, so sánh AP và xem số lượt được phát hiện với ngân sách 10% hoặc 20%.
4. Mở **Dữ liệu & kiểm chứng** để xem phân tập và kết quả tái lập đã lưu của 6 checkpoint.

## Nguồn và giới hạn

- Notebook 01–06 cung cấp phân bố kết quả, nhãn Fail/Withdrawn, cửa sổ [0,28) và [0,56), đặc trưng và phân tập. data/scaler.csv lưu trung bình và độ lệch chuẩn tổng thể của 10 biến nhóm B sau điền trung vị trên Train giao thức C theo từng mốc.
- Notebook 07–10 cung cấp bảng k19_test_all_metrics và k19_test_all_alert_budget cho 44 cấu hình chính. AP là Average Precision. F1 trong giao diện là F1 lớp nguy cơ tại ngưỡng đã khóa.
- Notebook 11 cung cấp các bảng tổng hợp lỗi, hệ số LR, 12 ca mã hóa CASE, hành vi tuần và độ nhạy REF01. LR-B, LSTM, GRU và IMP01 tính trực tiếp với 7 ngày quan sát mỗi tuần. RF nhóm A chỉ có trong kết quả lưu sẵn. recurrent.py dùng NumPy với trọng số xuất từ 6 checkpoint C seed 42 và tham số Train của K17 trong data/recurrent.npz. Các ca phân tích lỗi không đại diện cho toàn bộ tập Test.
- Notebook 12 cung cấp k21_clean_checkpoint_summary. Giao diện hiển thị kết quả đã lưu và không huấn luyện lại mô hình.

Ứng dụng chạy độc lập với các bảng trích xuất, không cần notebook, dữ liệu định danh hay checkpoint. Kết quả hồi cứu chỉ dùng minh họa.

## Kiểm thử

    python -m unittest test_demo

Kiểm tra 72 điểm mô hình chuỗi với sai số tối đa 1e-6 và 24 điểm LR-B với sai số tuyệt đối tối đa 1e-8, quyết định cảnh báo, 44 ma trận nhầm lẫn và 88 ngân sách.

Chạy thêm python smoke_ui.py để kiểm tra các màn hình.


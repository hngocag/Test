# OULAD · Cảnh báo sớm
Chạy từ thư mục chứa app.py với Python 3.12

    python -m pip install -r requirements.txt
    python -m streamlit run app.py

Demo dùng kết quả Test đã khóa của Notebook 11. Chọn C, tuần 4, LR nhóm B rồi chuyển sang tuần 8 để xem thay đổi về số ca bỏ sót và cảnh báo nhầm. Tập đăng ký từng tuần có thể khác nhau.

Dữ liệu từ results/error_analysis của dự án GD01 OULAD. confusion.csv và coefficients.csv lần lượt là k20_error_confusion_audit.csv và k20_lr_xai_global_coefficients.csv. groups.csv chứa các cột tổng hợp từ k20_error_group_metrics.csv. Ứng dụng không dự đoán trên hồ sơ mới.

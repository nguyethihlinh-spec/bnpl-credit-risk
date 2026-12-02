# Dự đoán rủi ro tín dụng BNPL
Tiểu luận cuối kỳ học phần Khoa học dữ liệu và phân tích kinh doanh - Nguyễn Thị Hạnh Linh (MSHV: C26604021) - Trường Đại học Kinh tế - Luật, ĐHQG TP.HCM.

## Dữ liệu
Bộ dữ liệu Home Credit Default Risk (Kaggle):
https://www.kaggle.com/c/home-credit-default-risk
Tải 8 tệp CSV đầu vào và đặt vào thư mục `data/` (không đăng lại dữ liệu gốc theo điều khoản cuộc thi).

## Cách chạy
```bash
pip install -r requirements.txt
python bnpl_credit_risk.py
```
Toàn bộ kết quả thực nghiệm (bảng CSV, biểu đồ PNG và `summary.json`) được lưu trong tệp nén `outputs.zip`.
Đặt `FAST_MODE = True` ở đầu tệp mã nguồn nếu muốn chạy thử nghiệm nhanh trên mẫu con.

## Môi trường
Python 3.10 trở lên; khuyến nghị tối thiểu 16 GB RAM khi chạy toàn bộ dữ liệu.

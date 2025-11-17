Quản lý hồ sơ HSSV bằng OCR – Scan bảng điểm
===========================================

Tổng quan
---------
Ứng dụng một màn hình (Streamlit) cho phép:
- Upload ảnh/PDF bảng điểm
- OCR (Tesseract) trích xuất Họ tên, MSSV, Ngành, Ngày sinh, GPA
- Cho phép chỉnh sửa kết quả trích xuất trước khi lưu
- Lưu vào SQLite và liệt kê/tìm kiếm hồ sơ

Kiến trúc
---------
- Ứng dụng đơn: Streamlit + SQLite + pytesseract
- Không còn các thư mục client/server, mọi logic nằm trong `app.py`, `ocr_utils.py`, `db.py`

Yêu cầu cài đặt
---------------
1) Python 3.10+
2) Tesseract OCR
   - Windows: cài `Tesseract-OCR` (mặc định: `C:\Program Files\Tesseract-OCR\tesseract.exe`)
   - Khuyến nghị thêm dữ liệu ngôn ngữ Việt (vie.traineddata) vào thư mục `tessdata`

Cách chạy
---------
1) Tạo và kích hoạt venv (khuyến nghị):
   - Windows:
   ```
   python -m venv .venv
   .venv\Scripts\activate
   ```
2) Cài thư viện:
   ```
   pip install -r requirements.txt
   ```
3) Chạy ứng dụng:
   ```
   streamlit run app.py
   ```
4) Mở ứng dụng tại URL hiển thị (thường là `http://localhost:8501`).

Cấu hình OCR
------------
- Ứng dụng tự cố gắng dò `tesseract.exe` và `tessdata`. Nếu không tìm thấy, đặt biến môi trường:
  - `TESSERACT_PATH` = đường dẫn tới `tesseract.exe`
  - `TESSDATA_PREFIX` = thư mục chứa `tessdata`
- Ngôn ngữ OCR ưu tiên: `vie+eng` nếu có, nếu không sẽ dùng `eng`.

Ghi chú
------
- Độ chính xác OCR phụ thuộc chất lượng ảnh/PDF. Nên dùng ảnh rõ nét hoặc PDF xuất chuẩn.
- Regex parser được tối ưu cho mẫu bảng điểm phổ biến; nếu trường bạn dùng bố cục khác, có thể chỉnh trong `ocr_utils.parse_transcript_text`.



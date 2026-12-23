# Cài đặt và vận hành

Dùng [quy trình cài đặt](../README.md) từ thư mục gốc. Python đã kiểm tra là 3.13.7 trên Windows 64 bit. requirements.txt liệt kê phụ thuộc trực tiếp, requirements-lock.txt cố định cả phụ thuộc gián tiếp. Cài bản editable sau khi cài lock để Python tìm thấy ba package trong src. Khi chuyển vị trí thư mục, tạo môi trường riêng tại vị trí mới.

~~~powershell
.\.venv\Scripts\python.exe -X utf8 -m streamlit run src/app/main.py --server.port 8502
~~~

Lệnh trên dùng cổng 8502 nếu 8501 đang bận. Dừng bằng Ctrl+C. Nếu thiếu bản ghi mặc định, kiểm tra [dữ liệu](../data/README.md). Nếu lỗi import app, chạy lại bước pip install editable bằng đúng Python trong .venv.

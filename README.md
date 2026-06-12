# Animal Sound Retrieval

Project Flask dùng để truy hồi âm thanh động vật. Người dùng upload một file audio, hệ thống trích xuất đặc trưng âm thanh như MFCC, spectral features, ZCR rồi so khớp với dữ liệu đã index trong MySQL.

## 1. Yêu cầu cài đặt

Trước khi chạy project, cần cài:

- Python 3.10 trở lên
- MySQL Server
- Git
- Visual Studio Code hoặc terminal bất kỳ

## 2. Clone project

Mở terminal và chạy:

```cmd
cd /d D:\MMDB
git clone https://github.com/NgnDucAnh/Animal_Retrieval.git
cd Animal_Retrieval
```

Nếu bạn đã có sẵn folder project tại `D:\MMDB\Animal_Retrieval` thì chỉ cần mở terminal trong folder đó.

## 3. Tạo môi trường ảo

```cmd
python -m venv venv
venv\Scripts\activate
```

Khi kích hoạt thành công, terminal sẽ có dạng:

```cmd
(venv) D:\MMDB\Animal_Retrieval>
```

## 4. Cài thư viện Python

```cmd
pip install --upgrade pip
pip install -r requirements.txt
```

Các thư viện chính của project:

- `flask`
- `librosa`
- `numpy`
- `pandas`
- `scipy`
- `soundfile`
- `matplotlib`
- `scikit-learn`
- `mysql-connector-python`

## 5. Cấu hình MySQL

Mở file `config.py` và chỉnh phần `DB_CONFIG` theo MySQL trên máy của bạn:

```python
DB_CONFIG = {
    "host": "localhost",
    "user": "root",
    "password": "your_mysql_password",
    "database": "animal_sounds"
}
```

Trong đó:

- `user`: tài khoản MySQL
- `password`: mật khẩu MySQL
- `database`: tên database, project đang dùng `animal_sounds`

Lưu ý: MySQL Server phải đang chạy trước khi chạy app hoặc index dữ liệu.

## 6. Chuẩn bị dữ liệu âm thanh

Project đang dùng folder:

```txt
Animal-Sound/
```

Các thư mục dữ liệu đã xử lý cần có hậu tố `_Processed`, ví dụ:

```txt
Animal-Sound/
  Dog_Processed/
  Cat_Processed/
  Bear_Processed/
```

File âm thanh bên trong nên là định dạng `.wav`.

## 7. Tạo database và index dữ liệu

Trước tiên tạo database trong MySQL:

```sql
CREATE DATABASE IF NOT EXISTS animal_sounds
CHARACTER SET utf8mb4
COLLATE utf8mb4_unicode_ci;
```

Bạn có thể chạy câu lệnh trên bằng MySQL Workbench, phpMyAdmin hoặc terminal MySQL.

Chạy lệnh:

```cmd
python indexer.py
```

Script này sẽ:

- Kết nối MySQL
- Tạo lại bảng `audio_features`
- Quét các thư mục `*_Processed` trong `Animal-Sound`
- Trích xuất đặc trưng âm thanh
- Lưu dữ liệu đặc trưng vào MySQL

Nếu muốn chạy index từ giao diện web, có thể chạy app trước rồi bấm chức năng index trên web nếu giao diện có nút hỗ trợ.

## 8. Chạy ứng dụng

```cmd
python app.py
```

Khi chạy thành công, terminal sẽ hiển thị server tại:

```txt
http://localhost:5001
```

Mở trình duyệt và truy cập:

```txt
http://localhost:5001
```

## 9. Cách sử dụng

1. Mở web tại `http://localhost:5001`
2. Upload một file âm thanh
3. Chọn số lượng kết quả muốn xem nếu giao diện có tùy chọn
4. Bấm tìm kiếm
5. Xem các kết quả âm thanh giống nhất và các biểu đồ phân tích

## 10. Lỗi thường gặp

### Lỗi không kết nối được MySQL

Kiểm tra:

- MySQL Server đã chạy chưa
- `user` và `password` trong `config.py` đúng chưa
- MySQL có cho phép tài khoản đó kết nối local không

### Lỗi database rỗng

Nếu app báo database rỗng, hãy chạy:

```cmd
python indexer.py
```

Sau đó chạy lại:

```cmd
python app.py
```

### Lỗi thiếu thư viện

Chạy lại:

```cmd
pip install -r requirements.txt
```

### Lỗi không tìm thấy folder âm thanh

Kiểm tra trong `config.py`:

```python
ANIMAL_SOUND_DIR = os.path.join(BASE_DIR, "Animal-Sound")
```

Đảm bảo folder `Animal-Sound` nằm trong thư mục gốc của project.

## 11. Push code lên GitHub

Không nên push thư mục `venv` lên GitHub. File `.gitignore` nên có:

```gitignore
venv/
__pycache__/
*.pyc
.env
```

Các lệnh commit và push:

```cmd
git status
git add .
git commit -m "update project"
git push
```

Nếu push lần đầu lên nhánh mới, ví dụ nhánh `final`:

```cmd
git push -u origin final
```

## 12. Cấu trúc project

```txt
Animal_Retrieval/
  app.py                    # Flask app chính
  config.py                 # Cấu hình đường dẫn, audio, MySQL
  database.py               # Kết nối và thống kê database
  indexer.py                # Index dữ liệu âm thanh vào MySQL
  extract_audio_features.py # Trích xuất đặc trưng âm thanh
  pre_processing.py         # Tiền xử lý audio
  requirements.txt          # Danh sách thư viện Python
  audio_features.csv        # File dữ liệu đặc trưng nếu cần dùng dạng CSV
  Animal-Sound/             # Dữ liệu âm thanh
  templates/
    index.html              # Giao diện web
```

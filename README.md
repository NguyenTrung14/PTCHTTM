# PTCHTTM · Lọc tin rác và nội dung xúc phạm

Đề tài 12 · Nhóm 8 · INT14151

Một tin nhắn tiếng Anh có thể là tin rác, có nội dung xúc phạm, có cả hai dấu hiệu hoặc không có dấu hiệu nào. Hệ thống đưa cùng một tin qua hai bộ lọc DistilBERT độc lập và hiển thị riêng từng cảnh báo.

**Bản công khai** gồm mã nguồn của bốn Task, bộ đồng bộ, hướng dẫn và [bảng kết quả tổng hợp](ket-qua-validation.csv). Bạn có thể đọc mã và chạy kiểm thử giao thức ngay sau khi cài các thư viện bên dưới. Để phân loại tin, cần thêm gói dữ liệu và mô hình do nhóm quản lý riêng.

## Đọc mã theo luồng xử lý

| Phần | Việc thực hiện | Tệp nên đọc trước |
| --- | --- | --- |
| [Task1](Task1/smart-spam-filter/) | Làm sạch, xử lý trùng, chia tập và xây dựng mô hình SVM, Random Forest | [preprocess.py](Task1/smart-spam-filter/src/preprocess.py) |
| [Task2](Task2/) | Huấn luyện Bi-GRU và DistilBERT, so sánh bốn thuật toán, lưu phiên bản bằng MLflow | [compare.py](Task2/TV2%20-%20%C4%90%E1%BB%81%20t%C3%A0i%2012%20-%20L%E1%BB%8Dc%20spam%20v%C3%A0%20tin%20nh%E1%BA%AFn%20x%C3%BAc%20ph%E1%BA%A1m%20%28b%E1%BA%A3n%20%C4%91%E1%BA%A7y%20%C4%91%E1%BB%A7%29/TV2/src/evaluation/compare.py) · [registry.py](Task2/TV2%20-%20%C4%90%E1%BB%81%20t%C3%A0i%2012%20-%20L%E1%BB%8Dc%20spam%20v%C3%A0%20tin%20nh%E1%BA%AFn%20x%C3%BAc%20ph%E1%BA%A1m%20%28b%E1%BA%A3n%20%C4%91%E1%BA%A7y%20%C4%91%E1%BB%A7%29/TV2/src/models/registry.py) |
| [Task3](Task3/) | Nhận tin từ Streamlit, gọi FastAPI, lấy hai dự đoán và ghi lượt vào SQLite | [ui.py](Task3/app/ui.py) · [main.py](Task3/app/main.py) · [team.py](Task3/app/team.py) |
| [Task4](Task4/) | Kiểm tra đầu vào, tính lại điểm, kiểm thử API và chuẩn bị triển khai | [audit_models.py](Task4/ops/audit_models.py) · [ci.py](Task4/ops/ci.py) · [quy trình triển khai](Task4/.github/workflows/) |
| [Đồng bộ](DongBo/) | Kiểm tra phiên bản và mã băm, ghép kết quả theo tác vụ và mã mẫu | [lien_ket.py](DongBo/lien_ket.py) |

Một lần kiểm tra thành công tạo một mã lượt mới. Nếu cả hai bộ lọc đều cảnh báo, số lượt vẫn chỉ tăng một. Xem [cách lưu và đếm lượt](Task3/app/storage.py).

## Kết quả trên tập xác thực

| Mô hình | Tin rác · 774 SMS | Xúc phạm · 1.977 bài OLID |
| --- | ---: | ---: |
| SVM | 0,9665 | 0,6895 |
| Random Forest | 0,9170 | 0,6417 |
| Bi-GRU | 0,9405 | 0,6663 |
| **DistilBERT** | **0,9734** | **0,7720** |

Điểm trong bảng là macro-F1, trung bình F1 của hai lớp trong từng tác vụ. Nhóm chọn mô hình có macro-F1 cao nhất, xét độ trễ p95 thấp hơn nếu hòa điểm. Tổng cộng 2.751 mẫu xác thực cho 11.004 dự đoán từ bốn thuật toán.

- [UCI SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) có nhãn `ham` và `spam`.
- [OLID, tác vụ A](https://sites.google.com/site/offensevalsharedtask/olid) có nhãn `NOT` và `OFF`.

Mỗi nguồn chỉ cung cấp nhãn cho một tác vụ. Nhãn chưa biết được để trống. Tập kiểm thử cuối được giữ riêng.

Trong lần đối chiếu tích hợp với 20 tin xác thực của nhóm, hai cờ từ API trùng với hai cờ khi gọi mô hình trực tiếp ở cả 20 lượt. Kết quả này xác nhận hai cách chạy nhất quán. Độ chính xác của dự đoán phải được đánh giá bằng nhãn gốc.

## Chạy kiểm thử từ bản công khai

Mở PowerShell ở thư mục gốc của dự án trên máy có Python 3.13.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r .\Task4\ops\requirements-ci.txt
Set-Location .\Task4
..\.venv\Scripts\python.exe -B -m ops.ci
Set-Location ..
```

Khi không có dữ liệu riêng, bộ kiểm thử kiểm tra quy tắc độ dài, yêu cầu sai định dạng, quyền truy cập, trạng thái khi chưa nạp mô hình và cấu trúc lưu trữ. Quy trình CI/CD trong `Task4/.github/workflows` được giữ theo cấu trúc của Task4 và không chạy tự động từ gốc kho này.

## Chạy đầy đủ trên máy đã có gói của nhóm

Thành viên nhóm dùng bản bàn giao có các tập dữ liệu, bảng dự đoán, kho MLflow, trọng số, biên bản đối chiếu và môi trường Python đầy đủ. Giữ bốn thư mục Task cạnh nhau. Chạy từ thư mục chứa `PTCHTTM.cmd`.

```powershell
.\PTCHTTM.cmd dongbo
.\PTCHTTM.cmd kiemtra
.\PTCHTTM.cmd chay
```

Trong cửa sổ lệnh Windows, mỗi ký tự của khóa được hiển thị bằng một dấu `*`. Để trống khóa nào sẽ tắt quyền tương ứng. Khi cả hai bộ lọc sẵn sàng, mở [giao diện](http://127.0.0.1:8501) hoặc [trạng thái API](http://127.0.0.1:8000/health). Dừng bằng Ctrl+C.

Giữ riêng nội dung tin nhắn, dữ liệu phản hồi, cơ sở dữ liệu, khóa phiên và trọng số. Trình đồng bộ sẽ dừng nếu thiếu đầu vào hoặc mã băm không khớp.

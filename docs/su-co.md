# Xử lý sự cố

Chạy `mitus --info` trước. Lệnh này in thiết bị đang dùng và lý do bỏ qua GPU; gửi kèm khi báo lỗi.

| Triệu chứng | Nguyên nhân hay gặp | Cách xử lý |
|---|---|---|
| Có GPU nhưng chạy bằng CPU | Cài cả `onnxruntime` lẫn `onnxruntime-directml`, chỉ một gói có tác dụng | `pip uninstall -y onnxruntime onnxruntime-directml onnxruntime-gpu` rồi cài lại đúng một gói |
| NVIDIA trên Linux không dùng CUDA | `requirements.txt` cài bản CPU | Gỡ `onnxruntime`, cài `onnxruntime-gpu` |
| Laptop chọn nhầm GPU Intel | Máy có nhiều card | Thử `--device-id 0`, `--device-id 1` |
| Ảnh đầu tiên chậm | GPU biên dịch cho cỡ ảnh mới | Gọi `ocr.warmup([(cao, rộng)])` lúc khởi động |
| CPU bị chiếm hết | Mặc định dùng mọi nhân | `threads=4`, hoặc `--threads 4` |
| Hết bộ nhớ GPU | Nhiều chương trình dùng chung | `ocr.close()` khi xong việc, hoặc `--device cpu` |
| Ảnh ra chữ rác, độ tin thấp | Ảnh nằm ngang hoặc lộn ngược | `rotate=True`, hoặc `--rotate` |
| Báo hai cột bị đọc xen kẽ | Mặc định đọc theo hàng để hợp với bảng | `order="columns"`, hoặc `--columns` |
| Sót dòng | Chữ quá nhỏ hoặc quá mờ | `--draw thu_muc` để xem khung, rồi chụp lại rõ hơn |
| Nhiều dòng rác từ hoa văn, chữ ký | | `min_conf=.6`, hoặc `--min-conf 0.6` |
| Không mở được HEIC hoặc PDF | Chưa cài gói đọc | `pip install pillow-heif pypdfium2` |
| Train báo không có font tiếng Việt | Linux mới cài thiếu font | `apt install fonts-noto-core fonts-dejavu`, hoặc đặt `MITUS_FONTS=/thu/muc/font` |

## Biến môi trường

| Tên | Việc |
|---|---|
| `MITUS_DEVICE` | `auto`, `cuda`, `dml`, `cpu` |
| `MITUS_WEIGHTS` | Thư mục trọng số khác |
| `MITUS_TOKEN` | Mã truy cập của `mitus.serve` |
| `MITUS_FONTS` | Thư mục font thêm khi train, nhiều thư mục ngăn bằng `;` (Windows) hoặc `:` |

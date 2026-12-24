# Thay đổi

## 0.2.0

Cùng bộ trọng số với 0.1. Mã gọi `MitusOCR().read(...)` cũ chạy tiếp không phải sửa.

**Cần biết khi nâng cấp**

- Kết quả của `read()` có thêm khoá `row`. Thứ tự và ý nghĩa của `text`, `conf`, `box` giữ nguyên.
- `det_size` ngoài khoảng 64 tới 8192 báo lỗi thay vì trả về rỗng.
- Ảnh lớn chữ nhỏ được dò theo ô nên đọc lâu hơn trước, đổi lại không mất chữ. Muốn như cũ: `MitusOCR(tile=False)`.
- `ocr.timing` có thêm `load`, `crop`; `rec` không còn gồm thời gian cắt dòng.
- `ocr.timing` chỉ thấy lần đọc của chính luồng đang gọi.

**Lỗi đã sửa**

- Nhiều luồng dùng chung GPU làm sập cả tiến trình.
- Ảnh dài, ảnh lớn mất phần lớn chữ mà không báo.
- PNG nền trong suốt, mảng 16 bit, số thực 0..1, bool cho kết quả rỗng hoặc rác.
- Ảnh PIL bỏ qua cờ xoay EXIF.
- Máy không có GPU DirectX 12 không tự về CPU.
- Bộ nhớ GPU tăng mãi theo số cỡ ảnh đã gặp.
- Lệnh train trong README ghi đè trọng số đã phát hành bằng bản kém hơn.
- `export.py` không chạy với PyTorch 2.9 trở lên.

**Mới**

- Cài bằng pip, lệnh `mitus`, máy chủ `python -m mitus.serve`.
- Đọc PDF, TIFF nhiều trang, HEIC, ảnh trong clipboard, cả thư mục.
- `rotate`, `words`, `order="columns"`, `region`, `min_conf`, `symbols`, `read_text`, `read_lines`, `warmup`, `close`.
- Xuất JSON Lines, TSV, hOCR, ảnh có khung.
- Kiểm thử tự động trên Windows và Linux.

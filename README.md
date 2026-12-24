# Mitus AI

Model OCR đọc chữ in tiếng Việt và tiếng Anh, thiết kế để chạy nhanh trên GPU đời thấp.

- **MitusDet** (~0,5 triệu tham số) dò các dòng chữ, **MitusRec** (~1,9 triệu tham số) đọc từng dòng.
- Chỉ dùng Conv/BatchNorm/ReLU, chạy fp16 trên GPU, đọc 8 dòng một lượt.
- Chạy qua ONNX Runtime: DirectML (GPU NVIDIA, AMD, Intel có DirectX 12), CUDA, hoặc CPU.
- Train từ đầu bằng ảnh chữ tự sinh (`mitus/synth.py`), không dùng trọng số của bên khác.

## Cài

```
pip install git+https://github.com/quankhaiyang-afk/mitus-ai
```

Đọc thêm PDF và ảnh HEIC của iPhone: `pip install pypdfium2 pillow-heif`. Muốn sửa mã thì tải repo về rồi `pip install -r requirements.txt`; mọi lệnh `mitus` dưới đây khi đó là `python -m mitus`.

## Dùng ở dòng lệnh

```
mitus anh.png                              # in chữ ra màn hình
mitus hoa_don.jpg --rows                   # các ô cùng hàng nằm trên một dòng, dán được vào Excel
mitus thu_muc -r --out-dir ket_qua --skip-existing    # cả thư mục, chạy lại thì làm tiếp phần dở
mitus scan.pdf --rotate -f jsonl -o kq.jsonl          # PDF, tự dựng trang nằm ngang
mitus --clipboard                          # ảnh vừa chụp bằng Win+Shift+S
mitus --info                               # máy đang dùng thiết bị nào, vì sao không dùng GPU
```

`-f` nhận `text`, `rows`, `json`, `jsonl`, `tsv`, `hocr`. `--draw thu_muc` lưu ảnh có khung quanh từng dòng để xem dòng nào sót. Ảnh hỏng được báo ra stderr, các ảnh còn lại vẫn đọc tiếp, mã thoát là 1. Xem hết bằng `mitus --help`.

## Dùng trong Python

```python
from mitus import MitusOCR, pages

ocr = MitusOCR()                           # tự chọn CUDA > DirectML > CPU, GPU lỗi thì lùi dần về CPU
for d in ocr.read("anh.png"):
    print(d["text"], d["conf"], d["row"], d["box"])

ocr.read_text("hoa_don.jpg")               # chữ thuần, các ô cùng hàng cách nhau bằng tab
ocr.read(anh, min_conf=.6, rotate=True, words=True, order="columns", region=(0, 0, 600, 200))
for trang in pages("scan.pdf"):
    print(ocr.read_text(trang))
```

`read()` nhận đường dẫn, bytes, tệp đang mở, mảng numpy (8/16 bit, số thực, bool) và ảnh PIL. Ảnh có kênh trong suốt, cờ xoay EXIF được xử lý sẵn. Gọi từ nhiều luồng được.

## Máy chủ HTTP

```
python -m mitus.serve --port 8765
curl --data-binary @anh.png "http://127.0.0.1:8765/read?rotate=1"
```

Mặc định chỉ nghe trên máy này. Muốn máy khác gọi được thì đặt biến môi trường `MITUS_TOKEN`, chạy với `--host 0.0.0.0`, và gửi kèm `Authorization: Bearer <mã>`. `GET /health` để giám sát.

## Train và đo

```
pip install -r requirements-train.txt
python train.py det --resume
python train.py rec --resume
python export.py
python bench.py --errors                   # in luôn các dòng đọc sai
python bench.py --samples anh_cua_toi      # đo trên ảnh của bạn, mỗi ảnh kèm tệp .txt cùng tên
```

Train cần PyTorch bản CUDA. Nên chạy lần lượt từng mạng để không hết RAM. `--resume` train tiếp lượt đang dở, `--init` tinh chỉnh từ trọng số đang có. Trọng số trong `weights/` chỉ bị ghi đè khi bản mới chấm điểm cao hơn. Ctrl+C là lưu lại rồi dừng.

## Kết quả

9 ảnh trong `samples/` (213 dòng, dàn trang bằng HTML, 2 ảnh làm nghiêng/mờ/nhiễu), đo bằng `bench.py`, cùng một bộ trọng số:

| | Ký tự đúng | Dòng đúng hoàn toàn |
|---|---|---|
| v0.1, DirectML fp16 | 99,30% | 89,2% |
| v0.2, DirectML fp16 | 99,44% | 91,5% |
| v0.2, CPU | 99,44% | 91,5% |

Ảnh khó, dựng từ chính bộ mẫu:

| | v0.1 | v0.2 |
|---|---|---|
| Ảnh chụp màn hình dài 640x7800 | 12/492 dòng | 492/492 dòng |
| Tấm ghép 3840x3900 | 113/1476 dòng | 1476/1476 dòng |
| Cả 9 ảnh thu nhỏ còn 0,67 | 97,3% | 99,2% |
| Cả 9 ảnh thu nhỏ còn 0,5 | 84,6% | 94,8% |

Tốc độ, trung vị mỗi ảnh, đo xen kẽ hai bản trên cùng một máy đang chạy việc khác: RTX 2060 qua DirectML 21 ms (v0.1: 20 ms, v0.2 chậm hơn một chút vì cắt dòng kỹ hơn); CPU i5-12400F khoảng 125 ms (v0.1: khoảng 400 ms).

Cách cắt dòng và dữ liệu train đã được chỉnh sau khi xem lỗi trên chính bộ ảnh này, nên độ đúng trên ảnh lạ có thể thấp hơn.

Gặp trục trặc: xem [docs/su-co.md](docs/su-co.md).

## Giới hạn

- Chưa học chữ viết tay, chữ dọc, chữ nghiêng quá 45°.
- Chưa được kiểm trên ảnh chụp bằng điện thoại, và chưa đo trên GPU yếu hơn RTX 2060.

## Giấy phép

[MIT](LICENSE), áp dụng cho cả mã nguồn và trọng số trong `weights/`.

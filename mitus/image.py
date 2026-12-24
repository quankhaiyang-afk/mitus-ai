"""Đưa mọi kiểu đầu vào về ảnh xám uint8 [cao, rộng]."""
import io
import os

import cv2
import numpy as np


def _may_alpha(buf):
    """PNG kiểu màu 3/4/6 và WebP có thể mang kênh trong suốt."""
    b = buf[:32].tobytes()
    return b[:8] == b"\x89PNG\r\n\x1a\n" and b[25] in (3, 4, 6) or b[:4] == b"RIFF" and b[12:16] in (b"VP8X", b"VP8L")


def _flatten(g, alpha):
    """Ghép ảnh xám lên nền trắng hoặc đen, chọn nền tương phản với phần nhìn thấy được."""
    a = alpha.astype(np.float32) / 255
    bg = 255 if (g * a).sum() < 128 * a.sum() else 0
    return (g * a + bg * (1 - a)).round().astype(np.uint8)


def _pillow(buf, name):
    from PIL import Image
    if buf[:5].tobytes() == b"%PDF-":
        raise ValueError(f"{name} là PDF, hãy đọc từng trang: for trang in mitus.pages(tệp): ocr.read(trang)")
    if buf[4:8].tobytes() == b"ftyp" and buf[8:12].tobytes() in (b"heic", b"heix", b"mif1", b"msf1", b"hevc"):
        try:
            import pillow_heif
        except ImportError:
            raise ValueError(f"{name} là ảnh HEIC, cần cài thêm: pip install pillow-heif") from None
        pillow_heif.register_heif_opener()
    try:
        with Image.open(io.BytesIO(buf)) as im:
            return to_gray(im)
    except (OSError, Image.DecompressionBombError) as e:
        raise ValueError(f"Không đọc được ảnh: {name} ({type(e).__name__})") from None


def _decode(buf, name):
    if not buf.size:
        raise ValueError(f"Tệp ảnh rỗng (0 byte): {name}")
    try:
        if _may_alpha(buf):
            img = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
            if img is not None and img.ndim == 3 and img.shape[2] == 4 and img[..., 3].min() < np.iinfo(img.dtype).max:
                return to_gray(img)
        img = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
    except cv2.error as e:                   # quá số điểm ảnh OpenCV cho phép, dữ liệu hỏng...
        raise ValueError(f"Không đọc được ảnh: {name} ({e.err or e})") from None
    return _pillow(buf, name) if img is None else img


def _to_u8(a):
    """Đưa mảng về uint8 0..255."""
    if a.dtype == np.uint8:
        return a
    unit = a.dtype.kind in "fb"
    a = np.nan_to_num(a.astype(np.float32))
    top = float(a.max())
    if unit and top <= 1:
        a = a * 255
    if top > 255:                            # ảnh 10/12/16 bit
        a = a * (255 / top)
    return np.clip(a, 0, 255).round().astype(np.uint8)


def to_gray(img):
    if isinstance(img, (str, os.PathLike)):
        return _decode(np.fromfile(img, np.uint8), os.fspath(img))   # imread hỏng với đường dẫn có dấu
    if isinstance(img, (bytes, bytearray, memoryview)):
        return _decode(np.frombuffer(img, np.uint8), f"{len(img)} byte")
    if hasattr(img, "convert"):
        from PIL import ImageOps
        img = ImageOps.exif_transpose(img)
        if img.mode in ("RGBA", "LA", "PA", "RGBa", "La") or "transparency" in img.info:
            a = np.asarray(img.convert("RGBA"))
            return _flatten(cv2.cvtColor(a, cv2.COLOR_RGBA2GRAY), a[..., 3])
        if img.mode[0] in "IF":              # convert("L") cắt cụt ở 255 thay vì co lại
            return to_gray(np.asarray(img))
        return np.asarray(img.convert("L"))
    if hasattr(img, "read"):
        return to_gray(img.read())
    if not isinstance(img, np.ndarray):
        raise TypeError(f"Ảnh phải là đường dẫn, bytes, tệp đang mở, mảng numpy hoặc ảnh PIL, đang nhận {type(img).__name__}")
    if img.ndim not in (2, 3) or not img.size:
        raise ValueError(f"Mảng ảnh phải là [cao, rộng] hoặc [cao, rộng, kênh] và không rỗng, đang nhận {img.shape}")
    img = _to_u8(img)
    if img.ndim == 2:
        return img
    if img.shape[2] == 1:
        return img[..., 0]
    if img.shape[2] not in (3, 4):
        raise ValueError(f"Số kênh phải là 1, 3 hoặc 4, đang nhận {img.shape}; mảng [kênh, cao, rộng] cần transpose(1, 2, 0)")
    if img.shape[2] == 4:
        return _flatten(cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY), img[..., 3])
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def pages(src, dpi=200):
    """Sinh lần lượt từng trang (ảnh xám). TIFF nhiều trang và PDF cho nhiều ảnh, còn lại cho một."""
    if not isinstance(src, (str, os.PathLike, bytes, bytearray, memoryview)):
        yield to_gray(src)
        return
    path = isinstance(src, (str, os.PathLike))
    buf = np.fromfile(src, np.uint8) if path else np.frombuffer(src, np.uint8)
    if buf[:4].tobytes() in (b"II*\0", b"MM\0*"):
        ok, ims = cv2.imdecodemulti(buf, cv2.IMREAD_GRAYSCALE)
        if ok and len(ims) > 1:
            yield from ims
            return
    if buf[:5].tobytes() == b"%PDF-":
        try:
            import pypdfium2
        except ImportError:
            raise ValueError("Đọc PDF cần cài thêm: pip install pypdfium2") from None
        try:
            pdf = pypdfium2.PdfDocument(buf.tobytes())
        except pypdfium2.PdfiumError as e:                   # hỏng hoặc có mật khẩu
            raise ValueError(f"Không mở được PDF{' ' + os.fspath(src) if path else ''}: {e}") from None
        try:
            for i in range(len(pdf)):
                yield to_gray(pdf[i].render(scale=dpi / 72, grayscale=True).to_numpy().copy())
        finally:
            pdf.close()
        return
    yield to_gray(src)

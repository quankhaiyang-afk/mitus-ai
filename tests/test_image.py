import cv2
import numpy as np
import pytest
from conftest import SAMPLES
from PIL import Image

from mitus.image import pages, to_gray

BILL = SAMPLES / "01_hoa_don.png"


def close(a, b, tol=2):
    """Hai ảnh xám giống nhau, cho lệch do làm tròn."""
    return a.dtype == np.uint8 and a.shape == b.shape and np.abs(a.astype(int) - b.astype(int)).mean() < tol


def test_unicode_path(tmp_path, bill):
    p = tmp_path / "hoá đơn số 1.png"
    p.write_bytes(BILL.read_bytes())
    assert close(to_gray(p), bill)
    assert close(to_gray(str(p)), bill)


def test_empty_file(tmp_path):
    p = tmp_path / "rong.png"
    p.write_bytes(b"")
    with pytest.raises(ValueError, match="rỗng"):
        to_gray(p)


def test_not_an_image(tmp_path):
    p = tmp_path / "sai.png"
    p.write_bytes(b"khong phai anh")
    with pytest.raises(ValueError, match="sai.png"):
        to_gray(p)


def test_huge_dimensions(tmp_path):
    import struct
    import zlib
    chunk = lambda k, d: struct.pack(">I", len(d)) + k + d + struct.pack(">I", zlib.crc32(k + d))
    p = tmp_path / "bom.png"
    p.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 60000, 60000, 8, 0, 0, 0, 0))
                  + chunk(b"IDAT", zlib.compress(b"0")) + chunk(b"IEND", b""))
    with pytest.raises(ValueError, match="bom.png"):
        to_gray(p)


@pytest.mark.parametrize("bad", [None, 5, [1, 2]])
def test_wrong_type(bad):
    with pytest.raises(TypeError, match=type(bad).__name__):
        to_gray(bad)


@pytest.mark.parametrize("kind", [bytes, bytearray, memoryview])
def test_bytes(kind, bill):
    assert close(to_gray(kind(BILL.read_bytes())), bill)
    with pytest.raises(ValueError):
        to_gray(kind(b""))


def test_file_object(bill):
    with open(BILL, "rb") as f:
        assert close(to_gray(f), bill)


@pytest.mark.parametrize("shape", [(0, 0), (0, 5, 3), (4,), (1, 2, 3, 4)])
def test_bad_shape(shape):
    with pytest.raises(ValueError, match="Mảng ảnh"):
        to_gray(np.zeros(shape, np.uint8))


def test_channels(bill):
    assert close(to_gray(bill[..., None]), bill)
    assert close(to_gray(np.dstack([bill] * 3)), bill)
    with pytest.raises(ValueError, match="transpose"):
        to_gray(np.stack([bill] * 3))


def test_16_bit(bill):
    assert close(to_gray(bill.astype(np.uint16) * 257), bill)
    assert close(to_gray(bill.astype(np.int64)), bill)      # số nguyên rộng nhưng vẫn là 0..255


def test_float(bill):
    assert close(to_gray((bill / 255).astype(np.float32)), bill)
    assert close(to_gray(bill.astype(np.float64)), bill)
    a = (bill / 255).astype(np.float32)
    a[0, 0] = np.nan
    assert close(to_gray(a), bill)


def test_bool(ocr, bill):
    assert set(np.unique(to_gray(bill > 128))) == {0, 255}
    assert len(ocr.read(bill > 128)) >= 40


def cutout(bill, ink=0):
    """Chữ màu ink trên nền trong suốt."""
    return np.dstack([np.full_like(bill, ink)] * 3 + [255 - bill])


@pytest.mark.parametrize("ext", ["png", "webp"])
@pytest.mark.parametrize("ink", [0, 255])
def test_transparent_file(tmp_path, ocr, bill, ext, ink):
    p = tmp_path / f"a.{ext}"
    Image.fromarray(cutout(bill, ink)).save(p, lossless=True)
    assert len(ocr.read(p)) >= 40


def test_transparent_pil(ocr, bill):
    im = Image.fromarray(cutout(bill))
    assert len(ocr.read(im)) >= 40
    assert len(ocr.read(im.convert("LA"))) >= 40


def test_pil_deep(bill):
    assert close(to_gray(Image.fromarray(bill.astype(np.uint16) * 257)), bill)
    assert close(to_gray(Image.fromarray(bill.astype(np.int32) * 257)), bill)
    assert close(to_gray(Image.fromarray(bill.astype(np.float32))), bill)


@pytest.mark.parametrize("tag,turn", [(3, 180), (6, 90), (8, 270)])
def test_exif(tmp_path, bill, tag, turn):
    e = Image.Exif()
    e[274] = tag
    p = tmp_path / "dt.jpg"
    Image.fromarray(bill).rotate(turn, expand=True).save(p, exif=e, quality=95)
    assert close(to_gray(p), bill, 4)
    with Image.open(p) as im:
        assert close(to_gray(im), bill, 4)


@pytest.mark.parametrize("ext", ["tga", "pcx"])
def test_pillow_only_format(tmp_path, bill, ext):
    p = tmp_path / f"a.{ext}"
    Image.fromarray(bill).save(p)
    assert close(to_gray(p), bill)


def test_heic(tmp_path, bill):
    try:
        import pillow_heif
    except ImportError:
        with pytest.raises(ValueError, match="pillow-heif"):
            to_gray(b"\0\0\0\x18ftypheic" + bytes(16))
        return
    pillow_heif.register_heif_opener()
    p = tmp_path / "iphone.heic"
    Image.fromarray(bill).convert("RGB").save(p, quality=90)
    assert close(to_gray(p), bill, 4)


def test_tiff_pages(tmp_path, bill):
    p = tmp_path / "scan.tif"
    Image.fromarray(bill).save(p, save_all=True, append_images=[Image.fromarray(255 - bill)])
    for src in (p, p.read_bytes()):
        a, b = pages(src)
        assert close(a, bill) and close(b, 255 - bill)
    assert len(list(pages(BILL))) == len(list(pages(bill))) == 1


def test_pdf(tmp_path, ocr, bill):
    p = tmp_path / "scan.pdf"
    Image.fromarray(bill).save(p, save_all=True, append_images=[Image.fromarray(bill)], resolution=96)
    try:
        import pypdfium2  # noqa: F401
    except ImportError:
        with pytest.raises(ValueError, match="pypdfium2"):
            list(pages(p))
        return
    got = list(pages(p))
    assert len(got) == 2 and all(len(ocr.read(g)) >= 40 for g in got)
    with pytest.raises(ValueError, match="PDF"):
        list(pages(b"%PDF-1.4 hong"))


def test_pdf_hint():
    with pytest.raises(ValueError, match="mitus.pages"):
        to_gray(b"%PDF-1.7 ...")

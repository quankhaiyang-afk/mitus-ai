import json
import shutil

import pytest
from conftest import SAMPLES

import mitus.ocr
from mitus.cli import main

CARD = str(SAMPLES / "05_danh_thiep.png")


@pytest.fixture(autouse=True)
def shared_model(monkeypatch, ocr):
    """Dùng chung một model cho nhanh; made giữ các tham số mà dòng lệnh truyền vào."""
    made = []
    monkeypatch.setattr(mitus.ocr, "MitusOCR", lambda **kw: made.append(kw) or ocr)
    return made


def run(capsys, *args):
    code = main([str(a) for a in args])
    out = capsys.readouterr()
    return code, out.out, out.err


def test_text(capsys):
    code, out, err = run(capsys, CARD)
    assert code == 0 and not err and out.splitlines()[1] == "Trần Thị Ví Dụ"


def test_json(capsys):
    code, out, _ = run(capsys, CARD, "--json")
    assert code == 0 and len(json.loads(out)[CARD]) == 7


def test_bad_image_does_not_stop_the_rest(capsys, tmp_path):
    (tmp_path / "hong.png").write_bytes(b"x")
    code, out, err = run(capsys, tmp_path / "hong.png", tmp_path / "khong_co.png", CARD, "--json")
    assert code == 1 and list(json.loads(out)) == [CARD]
    assert "hong.png" in err and "khong_co.png" in err


def test_streams_results(capsys, ocr, monkeypatch):
    seen, read = [], ocr.read

    def spy(p, **kw):
        seen.append(capsys.readouterr().out)
        return read(p, **kw)
    monkeypatch.setattr(ocr, "read", spy)
    main([CARD, CARD])
    assert "XƯỞNG GỐM" in seen[1]


def test_wildcard(capsys, tmp_path):
    for n in ("b", "a", "[1]"):
        shutil.copy(CARD, tmp_path / f"{n}.png")
    code, out, _ = run(capsys, tmp_path / "[ab].png", tmp_path / "[1].png", "--json")
    assert code == 0 and [k[-7:] for k in json.loads(out)] == [str(tmp_path / n)[-7:] for n in ("a.png", "b.png", "[1].png")]
    code, _, err = run(capsys, tmp_path / "*.bmp")
    assert code == 1 and "*.bmp" in err


def test_folder(capsys, tmp_path):
    (tmp_path / "con").mkdir()
    shutil.copy(CARD, tmp_path / "a.PNG")
    shutil.copy(CARD, tmp_path / "con" / "b.png")
    (tmp_path / "ghi_chu.txt").write_text("x")
    assert len(json.loads(run(capsys, tmp_path, "--json")[1])) == 1
    assert len(json.loads(run(capsys, tmp_path, "-r", "--json")[1])) == 2
    (tmp_path / "rong").mkdir()
    assert run(capsys, tmp_path / "rong")[0] == 1


def test_multi_page(capsys, tmp_path):
    from PIL import Image
    p = tmp_path / "scan.tif"
    with Image.open(CARD) as im:
        im.save(p, save_all=True, append_images=[im])
    assert list(json.loads(run(capsys, p, "--json")[1])) == [str(p), f"{p}#2"]


def test_out(capsys, tmp_path):
    code, out, _ = run(capsys, CARD, "-o", tmp_path / "kq.txt")
    assert code == 0 and out == ""
    assert (tmp_path / "kq.txt").read_bytes().startswith("XƯỞNG GỐM".encode())


def test_jsonl(capsys, tmp_path):
    code, out, _ = run(capsys, tmp_path / "khong_co.png", CARD, "-f", "jsonl")
    bad, good = map(json.loads, out.splitlines())
    assert code == 1 and "error" in bad and (good["width"], good["height"], len(good["lines"])) == (700, 400, 7)


def test_tsv(capsys, tmp_path):
    run(capsys, CARD, CARD, "-f", "tsv", "-o", tmp_path / "a.tsv")
    raw = (tmp_path / "a.tsv").read_bytes()
    assert raw.startswith(b"\xef\xbb\xbfimage\trow") and raw.count(b"\n") == 1 + 14


def test_hocr(capsys):
    from xml.etree import ElementTree
    assert ElementTree.fromstring(run(capsys, CARD, "-f", "hocr")[1].encode()).tag.endswith("html")


def test_draw(capsys, tmp_path):
    from PIL import Image
    shutil.copy(CARD, tmp_path / "danh thiếp.png")
    run(capsys, tmp_path / "danh thiếp.png", "--draw", tmp_path / "khung")
    with Image.open(tmp_path / "khung" / "danh thiếp.png.png") as im:
        assert im.size == (700, 400) and len(im.convert("RGB").getcolors(1 << 24)) > 256


def test_same_name_in_two_folders():
    from mitus.cli import name_for
    files = ["a/1.png", "b/1.png", "b/1.jpg"]
    assert [name_for(f, files) for f in files] == ["a_1.png", "b_1.png", "1.jpg"]


def test_read_options(capsys, ocr, monkeypatch):
    got = {}
    monkeypatch.setattr(ocr, "read", lambda g, **kw: got.update(kw) or [])
    run(capsys, CARD, "--min-conf", ".5", "--rotate", "--columns", "--words", "--region", 1, 2, 3, 4)
    assert got == dict(min_conf=.5, symbols=False, rotate=True, words=True, region=[1, 2, 3, 4], order="columns")


def test_rows(capsys):
    assert "Nước mắm cốt 500ml\t1\t65.000\t65.000" in run(capsys, SAMPLES / "01_hoa_don.png", "--rows")[1].splitlines()


def test_stdin(capsys, monkeypatch):
    import io
    import types
    with open(CARD, "rb") as f:
        monkeypatch.setattr("sys.stdin", types.SimpleNamespace(buffer=io.BytesIO(f.read())))
    assert run(capsys, "-")[1].startswith("XƯỞNG GỐM")


def test_clipboard(capsys, monkeypatch):
    from PIL import Image, ImageGrab
    for got, code in ((Image.open(CARD), 0), ([CARD], 0), (None, 1), ([], 1)):
        monkeypatch.setattr(ImageGrab, "grabclipboard", lambda: got)
        assert run(capsys, "--clipboard")[0] == code


def test_usage(capsys):
    for args, code, text in ([["--version"], 0, "mitus 0."], [[], 2, "ít nhất một ảnh"], [["--help"], 0, "Đọc chữ tiếng Việt"]):
        with pytest.raises(SystemExit) as e:
            main(args)
        out = capsys.readouterr()
        assert e.value.code == code and text in out.out + out.err


def test_engine_options(capsys, shared_model):
    run(capsys, CARD, "--threads", 2, "--device-id", 1, "--weights", "w", "--device", "cpu", "--det-size", 640)
    assert shared_model == [dict(weights="w", device="cpu", det_size=640, threads=2, device_id=1)]


def test_time(capsys):
    _, out, err = run(capsys, CARD, "--time")
    assert "det" in err and " ms" in err and " ms" not in out


def test_time_counts_decoding(capsys, monkeypatch):
    import time

    import mitus.image
    pages = mitus.image.pages
    monkeypatch.setattr(mitus.image, "pages", lambda s: time.sleep(.05) or pages(s))
    assert float(run(capsys, CARD, "--time")[2].split("load ")[1].split()[0]) >= 50


@pytest.mark.parametrize("error,code", [(KeyboardInterrupt, 130), (BrokenPipeError, 0)])
def test_interrupted(monkeypatch, ocr, error, code):
    def stop(*a, **kw):
        raise error
    monkeypatch.setattr("sys.stdout", __import__("sys").stdout)
    monkeypatch.setattr(ocr, "read", stop)
    assert main([CARD]) == code


def test_info(capsys):
    code, out, _ = run(capsys, "--info")
    assert code == 0 and "đang dùng: CPUExecutionProvider fp32" in out and "OpenCV" in out


def test_out_dir_resumes(capsys, tmp_path, ocr, monkeypatch):
    for n in ("a.png", "a.jpg"):
        shutil.copy(CARD, tmp_path / n)
    (tmp_path / "hong.png").write_bytes(b"x")
    dst = tmp_path / "kq"
    assert run(capsys, tmp_path, "--out-dir", dst)[0] == 1
    assert sorted(p.name for p in dst.iterdir()) == ["a.jpg.txt", "a.png.txt"]
    (dst / "a.jpg.txt").unlink()
    calls, read = [], ocr.read
    monkeypatch.setattr(ocr, "read", lambda g, **kw: calls.append(1) or read(g, **kw))
    run(capsys, tmp_path, "--out-dir", dst, "--skip-existing")
    assert len(calls) == 1 and len(list(dst.iterdir())) == 2

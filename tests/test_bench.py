import pytest

import bench
from mitus.metrics import distance


@pytest.mark.parametrize("a,b,d", [("", "", 0), ("", "abc", 3), ("kitten", "sitting", 3), ("Hoá đơn", "Hóa đơn", 2), ("ab", "ba", 2)])
def test_distance(a, b, d):
    assert distance(a, b) == distance(b, a) == d


def test_score():
    assert bench.score(["b", "a"], ["a", "b"]) == (0, 2)                 # không xét thứ tự
    assert bench.score(["abx"], ["abc", "de"]) == (3, 0)                 # sai 1, thiếu 2
    assert bench.score(["abc", "thừa"], ["abc"]) == (4, 1)


def test_own_folder(tmp_path, capsys):
    (tmp_path / "a.jpg").write_bytes(b"")
    (tmp_path / "a.txt").write_text("Một\n\nHai  ba\n", "utf-8")
    (tmp_path / "b.png").write_bytes(b"")
    assert bench.load(tmp_path) == [(tmp_path / "a.jpg", ["Một", "Hai ba"])]
    assert "b.png" in capsys.readouterr().err


def test_image_without_text(tmp_path, capsys):
    bench.bench("thử", lambda p: ([], 1.), [(tmp_path / "trang.png", [])], 1, 0)
    assert "100.00%" in capsys.readouterr().out


def test_shows_wrong_lines(tmp_path, capsys):
    bench.bench("thử", lambda p: (["Hoá dơn", "đúng"], 1.), [(tmp_path / "a.png", ["Hoá đơn", "đúng", "sót dòng"])], 1, 0, errors=True)
    out = capsys.readouterr().out
    assert "nhãn: Hoá đơn\n    đọc:  Hoá dơn" in out and "(sót)" in out and "nhãn: đúng" not in out


@pytest.fixture
def small(tmp_path, ocr, monkeypatch):
    """Thư mục một ảnh mẫu, dùng chung model."""
    import shutil

    import mitus.ocr
    from conftest import SAMPLES
    for e in ("png", "txt"):
        shutil.copy(SAMPLES / f"05_danh_thiep.{e}", tmp_path)
    monkeypatch.setattr(mitus.ocr, "MitusOCR", lambda **kw: ocr)
    return ["--samples", str(tmp_path), "--runs", "1"]


def test_json(small, tmp_path):
    import json
    bench.main([*small, "--json", str(tmp_path / "kq.json")])
    res = json.loads((tmp_path / "kq.json").read_text("utf-8"))
    assert res["accuracy"] > .98 and res["images"][0]["image"] == "05_danh_thiep.png"


def test_min_accuracy(small):
    bench.main([*small, "--min-acc", ".9"])
    with pytest.raises(SystemExit, match="thấp hơn"):
        bench.main([*small, "--min-acc", ".9999"])


def test_first_and_p95(tmp_path, capsys):
    ms = iter([90., 5., 5., *range(1, 11)])
    row = bench.bench("thử", lambda p: (["a"], next(ms)), [(tmp_path / "a.png", ["a"])], 10, 3)["images"][0]
    assert row["first"] == 90 and row["ms"] == 5.5 and 9 < row["p95"] <= 10
    assert "90.0 ms" in capsys.readouterr().out

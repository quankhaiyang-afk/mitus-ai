"""Độ đúng trên samples/ không được thấp hơn mức đã công bố (chừa biên nhỏ cho khác biệt giữa các máy)."""
import pytest

import bench

FLOOR = {"01": .990, "02": .990, "03": .985, "04": .985, "05": .980, "06": .985, "07": .985, "08": .970, "09": .970}


@pytest.mark.parametrize("path,gold", bench.load(), ids=lambda v: getattr(v, "stem", ""))
def test_accuracy(ocr, path, gold):
    err, _ = bench.score([r["text"] for r in ocr.read(path)], gold)
    assert 1 - err / sum(map(len, gold)) >= FLOOR[path.stem[:2]]

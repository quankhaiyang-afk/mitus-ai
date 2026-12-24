"""Bộ sinh dữ liệu train."""
import random

import numpy as np
import pytest

from mitus import synth
from mitus.charset import CHAR2ID


@pytest.fixture
def font():
    fonts = synth.list_fonts()
    if not fonts:
        pytest.skip("máy không có font tiếng Việt")
    return fonts[0]


@pytest.fixture
def cache(tmp_path, monkeypatch):
    p = tmp_path / "fonts.txt"
    monkeypatch.setattr(synth, "CACHE", str(p))
    return p


def test_text_is_in_charset():
    random.seed(1)
    assert all(c in CHAR2ID for _ in range(300) for c in synth.text(random.randint(1, 40)))


def test_stale_font_cache(font, cache):
    real = synth.list_fonts()
    for old in ("", "C:/khong/con.ttf", font + "\nC:/khong/con.ttf"):
        cache.write_text(old, "utf-8")
        assert synth.list_fonts() == real


def test_no_font_is_not_cached(cache, monkeypatch):
    monkeypatch.setattr(synth.glob, "glob", lambda *a, **kw: [])
    assert synth.list_fonts() == [] and not cache.exists()


def test_no_font_message(cache, monkeypatch):
    monkeypatch.setattr(synth.glob, "glob", lambda *a, **kw: [])
    with pytest.raises(RuntimeError, match="apt install"):
        synth.split_fonts()


@pytest.mark.parametrize("names", [["a.ttf"], ["a.ttf", "b.ttf"], [f"{i}.ttf" for i in range(40)]])
def test_split_never_empty(monkeypatch, names):
    monkeypatch.setattr(synth, "list_fonts", lambda: names)
    train, held = synth.split_fonts(True), synth.split_fonts(False)
    assert train and held and set(train) | set(held) == set(names)
    assert len(names) == 1 or not set(train) & set(held)


def test_extra_font_folder(font, cache, tmp_path, monkeypatch):
    import shutil
    (tmp_path / "rieng" / "con").mkdir(parents=True)
    mine = shutil.copy(font, tmp_path / "rieng" / "con")
    monkeypatch.setenv("MITUS_FONTS", str(tmp_path / "rieng"))
    assert mine.replace("\\", "/") in synth.list_fonts()

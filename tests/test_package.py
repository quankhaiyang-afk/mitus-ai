import subprocess
import sys

import pytest
from conftest import ROOT

import mitus


def test_public_names():
    from mitus.ocr import MitusOCR
    assert mitus.MitusOCR is MitusOCR
    assert callable(mitus.pages)
    assert mitus.__version__.count(".") == 2
    with pytest.raises(AttributeError):
        mitus.khong_co


def test_import_is_light():
    code = "import sys, mitus, mitus.charset; sys.exit('onnxruntime' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code], cwd=ROOT).returncode == 0


def test_project_file():
    tomllib = pytest.importorskip("tomllib")
    p = tomllib.loads((ROOT / "pyproject.toml").read_text("utf-8"))
    mod, fn = p["project"]["scripts"]["mitus"].split(":")
    assert callable(getattr(__import__(mod, fromlist=[fn]), fn))
    assert (ROOT / p["tool"]["setuptools"]["package-dir"]["mitus.weights"] / "rec.onnx").exists()

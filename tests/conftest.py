import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SAMPLES = ROOT / "samples"


@pytest.fixture(scope="session")
def ocr():
    from mitus.ocr import MitusOCR
    return MitusOCR(device="cpu")


@pytest.fixture(scope="session")
def bill():
    """Ảnh hoá đơn mẫu dạng mảng xám."""
    from mitus.ocr import to_gray
    return to_gray(SAMPLES / "01_hoa_don.png")

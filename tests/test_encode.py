import unicodedata

import pytest

from mitus.charset import encode


def test_encode_normalizes():
    assert encode(unicodedata.normalize("NFD", "Đường số")) == encode("Đường số")
    with pytest.raises(ValueError, match="漢"):
        encode("a漢")

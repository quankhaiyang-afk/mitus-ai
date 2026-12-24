from mitus.charset import CHARS, NUM_CLASSES, decode, decode_words, encode


def test_no_duplicate():
    assert len(set(CHARS)) == len(CHARS) == NUM_CLASSES - 1


def test_round_trip():
    s = "Đường số 5, giá 12.000 ₫"
    ids = []
    for i in encode(s):
        ids += [0, i, i]                     # CTC: lặp lại và blank phải được gộp
    assert decode(ids)[0] == s


def test_repeated_char_needs_blank():
    a = encode("a")[0]
    assert decode([a, a])[0] == "a"
    assert decode([a, 0, a])[0] == "aa"


def test_empty():
    assert decode([0, 0, 0], [1, 1, 1]) == ("", 0.0)


def test_words():
    ids = [0, *encode("a"), 0, *encode(" "), 0, *encode("bb"), 0]
    assert decode_words(ids, [1] * len(ids)) == [("a", 1, 0, 3.5), ("b", 1, 3.5, 8)]
    assert decode_words([0, 0], [1, 1]) == []

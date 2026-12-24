"""Bảng ký tự của Mitus AI: tiếng Việt đầy đủ dấu, ASCII và ký hiệu hay gặp. Chỉ số 0 là blank của CTC."""
import string
import unicodedata

_VI = ("àáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵđ")
_SYM = "₫€£°–—“”‘’…•×±²³©®"
CHARS = " " + string.digits + string.ascii_letters + string.punctuation + _VI + _VI.upper() + _SYM
CHAR2ID = {c: i + 1 for i, c in enumerate(CHARS)}
NUM_CLASSES = len(CHARS) + 1


def encode(text):
    text = unicodedata.normalize("NFC", text)                # macOS hay cho dấu tách rời khỏi chữ
    bad = sorted(set(text) - CHAR2ID.keys())
    if bad:
        raise ValueError(f"Ký tự ngoài bảng chữ của Mitus: {' '.join(bad)}")
    return [CHAR2ID[c] for c in text]


def decode(ids, probs=None):
    """Giải mã CTC tham lam. Trả về (chữ, độ tin cậy trung bình)."""
    out, conf, prev = [], [], 0
    for k, i in enumerate(ids):
        i = int(i)
        if i and i != prev:
            out.append(CHARS[i - 1])
            if probs is not None:
                conf.append(float(probs[k]))
        prev = i
    return "".join(out).strip(), (sum(conf) / len(conf) if conf else 0.0)


def decode_words(ids, probs):
    """Tách kết quả CTC thành từ: [(chữ, độ tin, bước đầu, bước cuối)]. Ranh giới hai từ là chỗ mạng đọc ra dấu cách."""
    out, cur, prev, start = [], [], 0, 0.
    for k, i in enumerate([*map(int, ids), 0]):
        if i and i != prev:
            if CHARS[i - 1] == " ":
                if cur:
                    out.append((cur, start, k + .5))
                cur, start = [], k + .5
            else:
                cur.append((CHARS[i - 1], float(probs[k])))
        prev = i
    if cur:
        out.append((cur, start, float(len(ids))))
    return [("".join(c for c, _ in w), sum(p for _, p in w) / len(w), a, b) for w, a, b in out]

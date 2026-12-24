"""Sinh ảnh chữ Việt/Anh ngẫu nhiên để train. Không cần tải bộ dữ liệu nào."""
import glob
import io
import os
import random
import re
import unicodedata
import zlib

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from .charset import CHAR2ID, CHARS

# ---------------------------------------------------------------- chữ
ONSETS = "b c ch d đ g gi h kh l m n ng nh ph qu r s t th tr v x".split() + [""]
RIMES = ("a ac ach ai am an ang anh ao ap at au ay ăc ăm ăn ăng ăp ăt âc âm ân âng âp ât âu ây e ec em en eng eo ep et "
         "ê êch êm ên ênh êp êt êu i ia ich iêc iêm iên iêng iêp iêt iêu im in inh ip it iu o oa oac oach oai oan oang "
         "oanh oat oay oăc oăn oăng oăt oc oe oen oet oi om on ong op ot ô ôc ôi ôm ôn ông ôp ôt ơ ơi ơm ơn ơp ơt u ua "
         "uân uât uây uc uê ui um un ung uôc uôi uôm uôn uông uôt up ut uy uya uyên uyêt uynh ư ưa ưc ưi ưng ươc ươi "
         "ươm ươn ương ươp ươt ưt ưu").split()
TONES = ["", "\u0300", "\u0301", "\u0309", "\u0303", "\u0323"]
VOW = "aăâeêioôơuưy"
COMMON = ("và của là có không được cho người một những các trong khi với này đã để từ đến ra vào hàng hóa đơn tổng cộng "
          "thành tiền số lượng giá ngày tháng năm khách sản phẩm địa chỉ điện thoại công ty trách nhiệm hữu hạn cổ phần "
          "thuế phường quận huyện tỉnh thành phố Hà Nội Hồ Chí Minh Đà Nẵng Việt Nam cộng hòa xã hội chủ nghĩa độc lập "
          "tự do hạnh phúc họ tên giới tính nam nữ quốc tịch quê quán nơi thường trú ngân hàng tài khoản chuyển khoản "
          "thanh toán giảm miễn phí vận giao nhận đặt mua bán cửa kho nhập xuất ghi chú ký hợp đồng bên giấy phép "
          "nguyễn trần lê phạm hoàng huỳnh phan vũ võ đặng bùi đỗ hồ ngô dương lý").split()
_en = None


def syllable():
    o, r = random.choice(ONSETS), random.choice(RIMES)
    if o == "qu" and r[0] in "uưoôơ":
        o = "h"
    if o == "gi" and r[0] in "iy":
        o = "d"
    if r[0] in "ieêy":
        o = {"c": "k", "g": "gh", "ng": "ngh"}.get(o, o)
    stop = re.search(r"(c|ch|p|t)$", r)
    t = random.choice(TONES[2:3] + TONES[5:] if stop else TONES)
    v = [i for i, c in enumerate(r) if c in VOW]
    mark = [i for i in v if r[i] in "ăâêôơư"]
    if mark:
        p = mark[-1] if r[:2] != "ưa" and r[:2] != "ưu" and r[:2] != "ưi" else mark[0]
    elif len(v) == 1 or (len(v) == 2 and v[-1] == len(r) - 1 and not (r in ("oa", "oe", "uy") and random.random() < .5)):
        p = v[0]
    else:
        p = v[1]
    return unicodedata.normalize("NFC", o + r[:p + 1] + t + r[p + 1:])


def english():
    global _en
    if _en is None:
        try:
            from pydoc_data.topics import topics
            _en = sorted(set(re.findall(r"\b[A-Za-z]{2,12}\b", " ".join(topics.values()))))
        except Exception:
            _en = ["the", "total", "invoice", "price", "date", "name", "email", "order"]
    return random.choice(_en)


def number():
    r, n = random.random(), random.randint
    if r < .25:
        s = f"{n(1, 99999) * 1000:,}"
        return (s.replace(",", ".") if random.random() < .6 else s) + random.choice(["", "", "đ", " đ", "₫", " VND"])
    if r < .4:
        return f"{n(1, 31):02d}{(d := random.choice('/-.'))}{n(1, 12):02d}{d}{n(1950, 2035)}"
    if r < .5:
        return f"{n(0, 23):02d}:{n(0, 59):02d}"
    if r < .62:
        return random.choice(["0", "+84 "]) + "".join(str(n(0, 9)) for _ in range(9))
    if r < .7:
        return f"{n(0, 100)}%"
    if r < .8:
        return f"{random.uniform(0, 999):.{n(1, 3)}f}".replace(".", random.choice(".,"))
    if r < .9:
        return "".join(random.choice("ABCDEFGHKLMNPQRSTVX0123456789-") for _ in range(n(4, 12)))
    return str(n(0, 10 ** n(1, 9)))


def token():
    r = random.random()
    if r < .45:
        w = syllable()
    elif r < .65:
        w = random.choice(COMMON)
    elif r < .8:
        w = english()
    elif r < .94:
        return number()
    elif r < .97:
        return english().lower() + random.choice(["@gmail.com", ".vn", ".com", "@" + english().lower() + ".vn"])
    else:
        return "".join(random.choice(CHARS[1:]) for _ in range(random.randint(1, 5)))
    r = random.random()
    w = w.capitalize() if r < .25 else w
    r = random.random()
    if r < .1:
        w += random.choice(",.:;!?")
    elif r < .13:
        w = random.choice(["({})", '"{}"', "“{}”", "[{}]", "- {}", "• {}"]).format(w)
    return w


def text(max_chars):
    s = token()
    while len(s) < max_chars:
        t = token()
        if len(s) + 1 + len(t) > max_chars:
            break
        s += " " + t
    if random.random() < .18:
        s = s.upper()
    s = "".join(c for c in s[:max_chars] if c in CHAR2ID).strip()
    return s or "0"


# ---------------------------------------------------------------- font
_fonts = {}
CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "fonts.cache.txt")


def list_fonts():
    """Các font trên máy vẽ được đủ dấu tiếng Việt (có lưu đệm)."""
    cache = CACHE
    if os.path.exists(cache):
        with open(cache, encoding="utf-8") as f:
            ok = f.read().split("\n")
        if all(map(os.path.isfile, ok)):                     # rỗng hoặc có font vừa bị gỡ thì dò lại
            return ok
    cand = []
    home = os.path.expanduser("~")
    for d in ("C:/Windows/Fonts", os.path.expandvars("%LOCALAPPDATA%/Microsoft/Windows/Fonts"), "/usr/share/fonts/**", "/usr/local/share/fonts/**",
              home + "/.fonts/**", home + "/.local/share/fonts/**", "/Library/Fonts/**", "/System/Library/Fonts/**", home + "/Library/Fonts/**",
              *(p + "/**" for p in os.environ.get("MITUS_FONTS", "").split(os.pathsep) if p)):
        for e in ("ttf", "otf", "ttc"):
            cand += glob.glob(f"{d}/*.{e}", recursive=True)
    probe = "ăâđêôơưẠạẤấẩẫậắằẳẵặẻẽếềểễệỉịọỏốồổỗộớờởỡợụủứừửữựỳỵỷỹ"
    ok = []
    for f in dict.fromkeys(cand):
        try:
            ft = ImageFont.truetype(f, 32)
            sig = lambda c: (ft.getmask(c).size, bytes(ft.getmask(c)))
            bad = {sig("\uffff"), sig("\u0fff")}
            s = [sig(c) for c in probe]
            if not bad & set(s) and len(set(s)) > len(probe) * .95 and sig("a") != sig("b"):
                ok.append(f.replace("\\", "/"))
        except Exception:
            pass
    if ok:
        with open(cache, "w", encoding="utf-8") as f:
            f.write("\n".join(ok))
    return ok


def split_fonts(train=True):
    """~10% font được giữ riêng để chấm điểm, không bao giờ dùng khi train."""
    f = list_fonts()
    if not f:
        raise RuntimeError("Không tìm thấy font nào vẽ đủ dấu tiếng Việt. Ubuntu/Debian: apt install fonts-noto-core fonts-dejavu")
    held = [p for p in f if zlib.crc32(os.path.basename(p).encode()) % 10 == 0]
    if not held or len(held) == len(f):                      # máy có quá ít font
        held = f[-1:]
    return ([p for p in f if p not in held] or f) if train else held


def font(path, size):
    k = (path, size)
    if k not in _fonts:
        if len(_fonts) > 600:
            _fonts.clear()
        _fonts[k] = ImageFont.truetype(path, size)
    return _fonts[k]


_missing = {}


def drawable(path, s):
    """Bỏ những ký tự mà font không có, để nhãn luôn khớp với ảnh."""
    m = _missing.setdefault(path, {})
    f = font(path, 24)
    if "" not in m:
        m[""] = bytes(f.getmask("\uffff"))
    for c in set(s):
        if c not in m:
            m[c] = c == " " or (bytes(f.getmask(c)) != m[""] and f.getbbox(c)[2] > 0 and any(bytes(f.getmask(c))))
    return re.sub(" +", " ", "".join(c for c in s if m[c])).strip()


# ---------------------------------------------------------------- ảnh
def colors():
    while True:
        bg, fg = random.randint(0, 255), random.randint(0, 255)
        if random.random() < .6:
            bg, fg = random.randint(200, 255), random.randint(0, 110)
        if abs(bg - fg) > 60:
            return bg, fg


def degrade(a, strong=1.0):
    """Mờ, nhiễu, đổi sáng, nén JPEG."""
    im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    if random.random() < .35 * strong:
        im = im.filter(ImageFilter.GaussianBlur(random.uniform(.3, 1.1)))
    a = np.asarray(im, np.float32)
    if random.random() < .4:
        a = a + np.linspace(random.uniform(-35, 35), random.uniform(-35, 35), a.shape[1], dtype=np.float32)[None]
    if random.random() < .4 * strong:
        a = a + np.random.randn(*a.shape).astype(np.float32) * random.uniform(2, 14)
    a = np.clip(a, 0, 255).astype(np.uint8)
    if random.random() < .35:
        b = io.BytesIO()
        Image.fromarray(a).save(b, "JPEG", quality=random.randint(30, 90))
        a = np.asarray(Image.open(b))
    return a


def line_image(s, path, H=32):
    """Vẽ một dòng rồi cắt sát chữ (có xê dịch) và đưa về cao H. Trả về mảng uint8 [H, W]."""
    size = random.choice([12, 14, 16, 18, 22, 28, 36, 48])
    f = font(path, size)
    x0, y0, x1, y1 = f.getbbox(s)
    gap = size * random.uniform(.05, .25) if random.random() < .08 else 0       # chữ giãn cách
    x1 += int(gap * (len(s) - 1))
    h, m = y1 - y0, size
    bg, fg = colors()
    im = Image.new("L", (x1 - x0 + 2 * m, h + 2 * m), bg)
    d = ImageDraw.Draw(im)
    if gap:
        x = m - x0
        for c in s:
            d.text((x, m - y0), c, fill=fg, font=f)
            x += f.getlength(c) + gap
    else:
        d.text((m - x0, m - y0), s, fill=fg, font=f)
    for side in (-1, 1):                                        # dòng bên cạnh lấn vào khung cắt
        if random.random() < .3:
            d.text((m - x0 + random.randint(-size, size), m - y0 + side * h * random.uniform(1.15, 1.6)),
                   drawable(path, text(len(s))) or "0", fill=fg, font=f)
    if random.random() < .06:
        y = m + h + random.randint(1, 4)
        d.line((0, y, im.width, y), fill=fg, width=1)
    if random.random() < .5:
        sh = random.uniform(-.25, .25) if random.random() < .5 else 0
        ro = random.uniform(-.035, .035) * min(1, 12 * h / im.width)
        cx, cy = im.width / 2, im.height / 2
        im = im.transform(im.size, Image.AFFINE, (1, sh, -sh * cy, ro, 1, -ro * cx), Image.BILINEAR, fillcolor=bg)
    j = lambda lo, hi: random.uniform(lo, hi) * h
    box = (m - j(0, .35), m - j(-.03, .4 if random.random() < .3 else .2), im.width - m + j(0, .35), im.height - m + j(-.03, .4 if random.random() < .3 else .2))
    w = max(8, round((box[2] - box[0]) * H / (box[3] - box[1]) * random.uniform(.88, 1.12)))
    im = im.resize((w, H), Image.BILINEAR, box=tuple(max(0, v) if i < 2 else min(v, im.size[i - 2]) for i, v in enumerate(box)))
    return degrade(np.asarray(im, np.float32))


def pad_width(a, W):
    """Kéo dài bên phải bằng màu nền cột cuối."""
    if a.shape[1] >= W:
        return a[:, :W]
    return np.concatenate([a, np.full((a.shape[0], W - a.shape[1]), np.median(a[:, -1]), a.dtype)], 1)


def page_image(fonts, S=640):
    """Trang giả SxS cùng mặt nạ lõi dòng chữ (cao 50%, thụt hai đầu 0.25h) ở tỉ lệ 1/4."""
    bg, fg = colors()
    im, mk = Image.new("L", (S, S), bg), Image.new("L", (S, S), 0)
    d, dm = ImageDraw.Draw(im), ImageDraw.Draw(mk)
    for _ in range(random.randint(0, 6)):                       # khối nền, hình gây nhiễu
        x, y, w, h = random.randint(-50, S), random.randint(-50, S), random.randint(10, 400), random.randint(10, 300)
        c = random.randint(0, 255)
        k = random.random()
        if k < .3:
            c = int(np.clip(bg + random.randint(-35, 35), 0, 255))
            if abs(c - fg) > 60:
                d.rectangle((x, y, x + w, y + h), fill=c)
        elif k < .5:
            d.ellipse((x, y, x + w, y + w), outline=c, width=random.randint(1, 5))
        elif k < .7:
            d.rectangle((x, y, x + w, y + h), outline=c, width=random.randint(1, 3))
        elif k < .85:
            d.line((x, y, x + w, y + h), fill=c, width=random.randint(1, 4))
        else:
            t = np.random.randint(0, 256, (max(1, h // 12), max(1, w // 12)), np.uint8)
            im.paste(Image.fromarray(t).resize((w, h), Image.BILINEAR), (x, y))
    y = random.randint(4, 60)
    base = random.choice([12, 14, 16, 18, 22, 26, 32, 44])
    path = random.choice(fonts)
    while y < S - 14:
        if random.random() < .15:
            path = random.choice(fonts)
        size = base if random.random() < .8 else random.randint(11, 70)
        x, hmax = random.randint(4, 60) if random.random() < .8 else random.randint(0, S // 2), 0
        while x < S - 20:
            f = font(path, size)
            s = drawable(path, text(random.randint(1, max(2, int((S - x) / size * 1.8)))))
            if s:
                b = f.getbbox(s)
                w, h = b[2] - b[0], b[3] - b[1]
                if x + w > S - 3 or y + h > S - 3:
                    break
                d.text((x - b[0], y), s, fill=fg, font=f)
                t, q = y + b[1], h * .25
                e = max(0, min(q, (w - 9) / 2))                 # ký tự hẹp ("1") vẫn giữ lõi rộng ≥ 9 px
                dm.rectangle((x + e, t + q, x + w - e, t + h - q), fill=255)
                x, hmax = x + w, max(hmax, b[3])
            x += int(size * random.uniform(1.6, 6))
            if random.random() < .5:
                break
        y += int(max(hmax, size) * random.uniform(1.08, 1.9))
        if random.random() < .12:                               # kẻ liền, kẻ đứt, chấm: không phải chữ
            a, g = random.choice([(S, 1), (random.randint(1, 9), random.randint(2, 7))])
            t = random.randint(1, 3)
            for x in range(random.randint(0, 60), S - random.randint(0, 60), a + g):
                d.rectangle((x, y, x + a - 1, y + t - 1), fill=fg)
            y += t + random.randint(3, 14)
    if random.random() < .4:
        r = random.uniform(-5, 5)
        im, mk = im.rotate(r, Image.BILINEAR, fillcolor=bg), mk.rotate(r, Image.BILINEAR)
    m = np.asarray(mk.resize((S // 4, S // 4), Image.BOX))      # độ phủ 0..255, giữ được phần lẻ của ô
    return degrade(np.asarray(im, np.float32), .7), m

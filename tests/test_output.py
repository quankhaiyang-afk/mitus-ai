"""Các định dạng xuất, kiểm bằng kết quả giả để không cần model."""
from mitus.output import as_text, as_tsv, hocr, rect

BOX = [[10., 20.], [110., 20.], [110., 40.], [10., 40.]]
RES = [{"text": "Bánh <mì> & sữa", "conf": .98, "row": 0, "box": BOX}, {"text": "12.000", "conf": .9, "row": 0, "box": BOX}]


def test_text():
    assert as_text("a.png", RES, (100, 200), False) == "Bánh <mì> & sữa\n12.000\n"
    assert as_text("a.png", RES, (100, 200), True).startswith("== a.png\n")


def test_tsv():
    assert rect([[1.2, 2.5], [9.1, 2], [9, 8], [1, 8.4]]) == (1, 2, 9, 7)
    assert as_tsv("a.png", RES, (100, 200), True).splitlines()[1] == "a.png\t0\t0.9\t10\t20\t100\t20\t12.000"


def test_hocr():
    from xml.etree import ElementTree
    words = [{"text": "Bánh", "conf": .5, "box": BOX}, {"text": "<mì>", "conf": 1, "box": BOX}]
    root = ElementTree.fromstring(hocr([("a'b\".png", RES, (100, 200)), ("b.png", [RES[0] | {"words": words}], (5, 5))]).encode())
    by = lambda c: [e for e in root.iter() if e.get("class") == c]
    assert by("ocr_page")[0].get("title") == "image \"a'b\".png\"; bbox 0 0 200 100"
    assert [w.text for w in by("ocrx_word")] == ["Bánh <mì> & sữa", "12.000", "Bánh", "<mì>"]
    assert by("ocr_line")[0].get("title") == "bbox 10 20 110 40" and by("ocrx_word")[2].get("title").endswith("x_wconf 50")

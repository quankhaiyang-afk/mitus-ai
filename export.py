"""Xuất weights/*.pt sang ONNX fp32 và fp16.  python export.py [--out DIR]"""
import argparse
import os

import numpy as np
import onnxruntime as ort
import torch

from mitus.model import DetExport, MitusDet, MitusRec, RecExport

try:
    from torch.onnx._internal.torchscript_exporter import onnx_proto_utils   # PyTorch 2.9 trở lên
except ImportError:
    from torch.onnx._internal import onnx_proto_utils

# Bộ xuất cũ chỉ cần gói `onnx` cho toán tử onnxscript tự chế, ở đây không có cái nào.
onnx_proto_utils._add_onnxscript_fn = lambda model, _: model


def export(kind, m, x, path):
    out = ["ids", "probs"] if kind == "rec" else ["map"]
    ax = {"x": {0: "n", 3: "w"}} if kind == "rec" else {"x": {0: "n", 2: "h", 3: "w"}}  # rec luôn cao 32
    ax |= {o: {0: "n", 1: "t"} if kind == "rec" else {0: "n", 2: "h4", 3: "w4"} for o in out}
    tmp = path + ".tmp"
    torch.onnx.export(m, x, tmp, input_names=["x"], output_names=out, dynamic_axes=ax, opset_version=17, dynamo=False)
    with torch.no_grad():
        want = m(x)
    want = [w.float().cpu().numpy() for w in (want if isinstance(want, tuple) else (want,))]
    got = ort.InferenceSession(tmp, providers=["CPUExecutionProvider"]).run(None, {"x": x.cpu().numpy()})
    gap = max(np.abs(w - g).max() for w, g in zip(want[-1:], got[-1:]))      # probs hoặc bản đồ dò
    if not gap < (.05 if x.dtype == torch.float16 else .001):
        os.remove(tmp)
        raise SystemExit(f"{path}: bản ONNX lệch {gap:.4f} so với PyTorch, giữ nguyên tệp cũ")
    os.replace(tmp, path)
    print(path, f"{os.path.getsize(path) / 1e6:.1f} MB, lệch tối đa {gap:.5f}")


ROOT = os.path.dirname(os.path.abspath(__file__))
NETS = {"rec": (MitusRec, RecExport, (2, 1, 32, 320)), "det": (MitusDet, DetExport, (1, 1, 320, 320))}


def main(argv=None):
    a = argparse.ArgumentParser(description="Xuất weights/*.pt sang ONNX fp32 và fp16.")
    a.add_argument("--weights", default=os.path.join(ROOT, "weights"), help="thư mục có rec.pt, det.pt")
    a.add_argument("--out", help="nơi ghi tệp .onnx (mặc định: cùng thư mục trọng số)")
    a = a.parse_args(argv)
    out = a.out or a.weights
    os.makedirs(out, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    for kind, (net, wrap, shape) in NETS.items():
        m = net()
        m.load_state_dict(torch.load(os.path.join(a.weights, f"{kind}.pt"), map_location="cpu"))
        m, x = wrap(m).eval(), torch.rand(shape)
        export(kind, m, x, os.path.join(out, f"{kind}.onnx"))
        export(kind, m.half().to(dev), x.half().to(dev), os.path.join(out, f"{kind}.fp16.onnx"))


if __name__ == "__main__":
    main()

"""Train Mitus AI.  python train.py rec   |   python train.py det   (xem --help)"""
import argparse
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, IterableDataset

from mitus import synth
from mitus.charset import decode, encode
from mitus.metrics import distance
from mitus.model import MitusDet, MitusRec


class Lines(IterableDataset):
    def __init__(self, bs, train=True, seed=0):
        self.bs, self.train, self.seed = bs, train, seed

    def __iter__(self):
        wi = torch.utils.data.get_worker_info()
        s = self.seed + (wi.id if wi else 0)
        random.seed(s), np.random.seed(s % 2**32)
        fonts = synth.split_fonts(self.train)
        while True:
            n, ims, txt = random.choice([8, 16, 24, 32]), [], []
            while len(ims) < self.bs:
                p = random.choice(fonts)
                t = synth.drawable(p, synth.text(random.randint(max(1, n // 3), n)))
                if not t:
                    continue
                im = synth.line_image(t, p)
                rep = sum(a == b for a, b in zip(t, t[1:]))
                if im.shape[1] <= 448 and im.shape[1] // 4 > len(t) + rep:
                    ims.append(im), txt.append(t)
            W = (max(i.shape[1] for i in ims) + 31) // 32 * 32
            x = torch.from_numpy(np.stack([synth.pad_width(i, W) for i in ims]))[:, None]
            ids = [encode(t) for t in txt]
            yield x, torch.tensor(sum(ids, [])), torch.tensor([len(i) for i in ids]), txt


class Pages(IterableDataset):
    def __init__(self, bs, train=True, seed=0):
        self.bs, self.train, self.seed = bs, train, seed

    def __iter__(self):
        wi = torch.utils.data.get_worker_info()
        s = self.seed + (wi.id if wi else 0)
        random.seed(s), np.random.seed(s % 2**32)
        fonts = synth.split_fonts(self.train)
        while True:
            p = [synth.page_image(fonts) for _ in range(self.bs)]
            yield torch.from_numpy(np.stack([a for a, _ in p]))[:, None], torch.from_numpy(np.stack([m for _, m in p]))[:, None]


def det_loss(o, y):
    y = y.float() / 255
    pos = y > .3
    bce = F.binary_cross_entropy_with_logits(o, y, reduction="none")
    neg = bce[~pos]
    k = min(neg.numel(), int(max(3 * y.sum().item(), 1000)))
    p = o.sigmoid()
    dice = 1 - (2 * (p * y).sum() + 1) / (p.sum() + y.sum() + 1)
    return bce[pos].sum() / pos.sum().clamp(min=1) + neg.topk(k)[0].mean() + bce.mean() + dice


def val_set(kind):
    """Bộ chấm điểm cố định, chỉ dùng font được giữ riêng."""
    it = iter(Lines(100, False, 777) if kind == "rec" else Pages(8, False, 777))
    return [next(it) for _ in range(20 if kind == "rec" else 10)]


@torch.no_grad()
def evaluate(kind, m, val, dev):
    m.eval()
    e = n = ok = tot = 0
    for b in val:
        with torch.autocast("cuda", torch.float16, enabled=dev == "cuda"):
            o = m(b[0].to(dev).float() / 255).float()
        if kind == "rec":
            for ids, t in zip(o.argmax(-1).cpu().tolist(), b[3]):
                p = decode(ids)[0]
                e, n, ok, tot = e + distance(p, t), n + len(t), ok + (p == t), tot + 1
        else:
            p, y = o > 0, b[1].to(dev) > 127
            e, n = e + (p & y).sum().item(), n + (p | y).sum().item()
    m.train()
    return (1 - e / n, f"ký tự đúng {100 * (1 - e / n):.2f}%  dòng đúng {100 * ok / tot:.2f}%") if kind == "rec" else (e / n, f"IoU {e / n:.4f}")


WEIGHTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "weights")


def save(x, path):
    """Ghi xong mới thay tệp cũ, mất điện giữa chừng không làm hỏng bản đang có."""
    torch.save(x, path + ".tmp")
    os.replace(path + ".tmp", path)


def held(kind, path, val, dev):
    """Điểm của trọng số đang có trong path, -1 nếu chưa có. Chỉ được ghi đè khi vượt điểm này."""
    if not os.path.exists(path):
        return -1
    m = MitusRec() if kind == "rec" else MitusDet()
    m.load_state_dict(torch.load(path, map_location="cpu"))
    v, msg = evaluate(kind, m.to(dev), val, dev)
    print(f"{path} đang có: {msg}. Chỉ ghi đè khi tốt hơn.", flush=True)
    return v


def main(argv=None):
    a = argparse.ArgumentParser()
    a.add_argument("kind", choices=["rec", "det"])
    a.add_argument("--steps", type=int, help="mặc định 16000 cho rec, 4000 cho det")
    a.add_argument("--bs", type=int)
    a.add_argument("--lr", type=float, default=2e-3)
    a.add_argument("--workers", type=int, default=4)
    a.add_argument("--resume", action="store_true", help="train tiếp lượt đang dở (weights/<kind>.ckpt)")
    a.add_argument("--init", action="store_true", help="lượt mới, bắt đầu từ weights/<kind>.pt")
    a.add_argument("--eval", action="store_true", help="chỉ chấm điểm weights/<kind>.pt rồi thoát")
    a.add_argument("--seed", type=int, help="cố định dữ liệu và khởi tạo để so sánh các lượt (mặc định: theo giờ)")
    a = a.parse_args(argv)
    a.steps = a.steps or {"rec": 16000, "det": 4000}[a.kind]
    if a.seed is not None:
        torch.manual_seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cudnn.benchmark = a.kind == "det"
    bs = a.bs or (128 if a.kind == "rec" else 12)
    m, DS = (MitusRec(), Lines) if a.kind == "rec" else (MitusDet(), Pages)
    path = os.path.join(WEIGHTS, f"{a.kind}.pt")
    if a.init:
        m.load_state_dict(torch.load(path, map_location="cpu"))
    m.to(dev)
    val = val_set(a.kind)
    if a.eval:
        if held(a.kind, path, val, dev) < 0:
            raise SystemExit(f"Không có {path}")
        return
    seed = int(time.time()) if a.seed is None else a.seed
    dl = DataLoader(DS(bs, True, seed), batch_size=None, num_workers=a.workers, prefetch_factor=2 if a.workers else None, pin_memory=dev == "cuda")
    opt = torch.optim.AdamW(m.parameters(), a.lr, weight_decay=.02)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps + 1, pct_start=.08)
    sc = torch.amp.GradScaler(enabled=dev == "cuda")
    best, run, t0, start, ck = held(a.kind, path, val, dev), None, time.time(), 0, os.path.join(WEIGHTS, f"{a.kind}.ckpt")
    if a.resume and not os.path.exists(ck):
        print(f"Không có {ck}: bắt đầu lượt mới" + ("" if a.init else " từ trọng số ngẫu nhiên. Muốn tinh chỉnh model đang có thì dùng --init."), flush=True)
    elif a.resume:
        c = torch.load(ck, map_location=dev)
        m.load_state_dict(c["m"]), opt.load_state_dict(c["opt"]), sch.load_state_dict({k: v for k, v in c["sch"].items() if k not in ("total_steps", "_schedule_phases")}), sc.load_state_dict(c["sc"])
        start = c["step"]
    if start >= a.steps:
        print(f"Lượt này đã xong {start} bước. Muốn train thêm thì tăng --steps.", flush=True)
        return
    os.makedirs(WEIGHTS, exist_ok=True)

    def keep(step):
        save({"m": m.state_dict(), "opt": opt.state_dict(), "sch": sch.state_dict(), "sc": sc.state_dict(), "best": best, "step": step}, ck)

    step, lost = start, 0
    try:
        for step, b in enumerate(dl, start + 1):
            x = b[0].to(dev, non_blocking=True).float() / 255
            with torch.autocast("cuda", torch.float16, enabled=dev == "cuda"):
                o = m(x)
            o = o.float()
            if a.kind == "rec":
                L = torch.full((o.shape[0],), o.shape[1], dtype=torch.long)
                loss = F.ctc_loss(o.log_softmax(-1).transpose(0, 1), b[1].to(dev), L, b[2], zero_infinity=True)
            else:
                loss = det_loss(o, b[1].to(dev))
            lost = 0 if torch.isfinite(loss) else lost + 1
            if lost > 20:
                raise SystemExit(f"Loss không còn là số từ bước {step - 20}. Giảm --lr rồi chạy lại với --resume.")
            if lost:
                continue
            opt.zero_grad(set_to_none=True)
            sc.scale(loss).backward()
            sc.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(m.parameters(), 5)
            sc.step(opt), sc.update(), sch.step()
            if step % 100 == 0:
                run = loss.item() if run is None else .8 * run + .2 * loss.item()
            if step % 500 == 0 or step >= a.steps:           # >= vì bước cuối có thể vừa bị bỏ qua do NaN
                v, msg = evaluate(a.kind, m, val, dev)
                if v > best:
                    best = v
                    save(m.state_dict(), path)
                keep(step)
                print(f"{a.kind} {step}/{a.steps} loss {run or 0:.4f}  {msg}  {(step - start) / (time.time() - t0):.1f} bước/s", flush=True)
            if step >= a.steps:
                break
    except KeyboardInterrupt:
        keep(step - 1 if step > start else start)            # bước đang dở có thể mới chạy một phần
        print(f"Đã dừng và lưu ở bước {max(step - 1, start)}. Chạy lại với --resume để train tiếp.", flush=True)


if __name__ == "__main__":
    main()

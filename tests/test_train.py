"""Vòng train, chạy vài bước với lô rất nhỏ. Cần torch và font có dấu tiếng Việt."""
import pytest

torch = pytest.importorskip("torch")
synth = pytest.importorskip("mitus.synth")
if not any(synth.list_fonts()):
    pytest.skip("máy không có font tiếng Việt", allow_module_level=True)

import train  # noqa: E402


@pytest.fixture
def go(tmp_path, monkeypatch):
    """go(điểm các lần chấm, *tham số) chạy train rec trong thư mục tạm."""
    monkeypatch.setattr(train, "WEIGHTS", str(tmp_path))
    monkeypatch.setattr(train, "val_set", lambda kind: [])
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    def run(scores, *args):
        it = iter(scores)
        monkeypatch.setattr(train, "evaluate", lambda *a: (next(it), "điểm giả"))
        train.main(["rec", "--bs", "2", "--workers", "0", *map(str, args)])
        return tmp_path
    return run


def ckpt(d):
    return torch.load(d / "rec.ckpt", map_location="cpu")


def test_saves_beside_the_script(go):
    d = go([.5], "--steps", 2)
    assert (d / "rec.pt").exists() and ckpt(d)["step"] == 2 and ckpt(d)["best"] == .5


def test_never_replaces_better_weights(go):
    d = go([.5], "--steps", 1)
    old = (d / "rec.pt").read_bytes()
    (d / "rec.ckpt").unlink()
    go([.9, .4], "--steps", 1, "--resume")                   # như người mới tải repo về rồi chạy lệnh trong README
    assert (d / "rec.pt").read_bytes() == old
    go([.4, .6], "--steps", 1, "--init")
    assert (d / "rec.pt").read_bytes() != old


def test_resume_without_checkpoint_says_so(go, capsys):
    go([.5], "--steps", 1, "--resume")
    assert "bắt đầu lượt mới" in capsys.readouterr().out


def test_resume_with_more_steps(go):
    go([.5], "--steps", 2)
    d = go([.5, .6], "--steps", 5, "--resume")
    assert ckpt(d)["step"] == 5 and ckpt(d)["sch"]["total_steps"] == 6


def test_resume_when_finished(go, capsys):
    d = go([.5], "--steps", 2)
    before = (d / "rec.ckpt").read_bytes()
    go([.5], "--steps", 2, "--resume")
    assert "đã xong 2 bước" in capsys.readouterr().out and (d / "rec.ckpt").read_bytes() == before


def test_save_is_atomic(tmp_path, monkeypatch):
    p = tmp_path / "a.pt"
    train.save({"a": 1}, str(p))
    old = p.read_bytes()

    def half(x, path):
        open(path, "wb").write(b"do dang")
        raise OSError("đĩa đầy")
    monkeypatch.setattr(torch, "save", half)
    with pytest.raises(OSError):
        train.save({"a": 2}, str(p))
    assert p.read_bytes() == old


def test_interrupt_keeps_progress(go, monkeypatch, capsys):
    ctc, n = train.F.ctc_loss, []

    def stop_at_4(*a, **kw):
        n.append(1)
        if len(n) == 4:
            raise KeyboardInterrupt
        return ctc(*a, **kw)
    monkeypatch.setattr(train.F, "ctc_loss", stop_at_4)
    d = go([], "--steps", 9)
    assert ckpt(d)["step"] == 3 and "--resume" in capsys.readouterr().out
    d = go([.5], "--steps", 5, "--resume")
    assert ckpt(d)["step"] == 5


def test_nan_loss_stops(go, monkeypatch, tmp_path):
    ctc = train.F.ctc_loss
    monkeypatch.setattr(train.F, "ctc_loss", lambda *a, **kw: ctc(*a, **kw) * float("nan"))
    with pytest.raises(SystemExit, match="--lr"):
        go([], "--steps", 99)
    assert not (tmp_path / "rec.ckpt").exists()


def test_nan_at_last_step_still_saves(go, monkeypatch):
    ctc, n = train.F.ctc_loss, []
    monkeypatch.setattr(train.F, "ctc_loss", lambda *a, **kw: n.append(1) or ctc(*a, **kw) * (float("nan") if len(n) == 3 else 1))
    assert ckpt(go([.5], "--steps", 3))["best"] == .5


def test_seed(go):
    runs = []
    for _ in range(2):
        d = go([.5], "--steps", 2, "--seed", 7)
        runs.append(torch.load(d / "rec.pt"))
        (d / "rec.pt").unlink()
    assert all(torch.equal(v, runs[1][k]) for k, v in runs[0].items())


def test_eval_only(go, capsys):
    with pytest.raises(SystemExit, match="Không có"):
        go([], "--eval")
    d = go([.5], "--steps", 1)
    old = (d / "rec.ckpt").read_bytes()
    go([.5], "--eval")
    assert "điểm giả" in capsys.readouterr().out and (d / "rec.ckpt").read_bytes() == old


def test_default_steps(go, monkeypatch):
    seen = {}

    class Stop(Exception):
        pass

    def sched(opt, lr, total_steps, **kw):
        seen["n"] = total_steps
        raise Stop
    monkeypatch.setattr(torch.optim.lr_scheduler, "OneCycleLR", sched)
    with pytest.raises(Stop):
        go([])
    assert seen["n"] == 16001

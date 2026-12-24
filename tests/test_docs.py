"""Lệnh ghi trong README phải tồn tại thật."""
import re

from conftest import ROOT

from mitus.cli import parser

README = (ROOT / "README.md").read_text("utf-8")


def test_commands_in_readme():
    lines = [re.split(r"\s{2,}#", l)[0].split() for l in README.splitlines() if l.startswith("mitus ")]
    assert len(lines) >= 6
    for args in lines:
        parser().parse_args(args[1:])                        # tuỳ chọn không có thì thoát với lỗi


def test_links_in_readme():
    for target in re.findall(r"\]\((?!http)([^)#]+)", README):
        assert (ROOT / target).exists(), target


def test_environment_names():
    code = "".join(p.read_text("utf-8") for p in (ROOT / "mitus").glob("*.py"))
    names = re.findall(r"`(MITUS_\w+)`", (ROOT / "docs" / "su-co.md").read_text("utf-8"))
    assert len(names) >= 4 and all(n in code for n in names)


def test_changelog_has_current_version():
    import mitus
    assert f"## {mitus.__version__}" in (ROOT / "CHANGELOG.md").read_text("utf-8")

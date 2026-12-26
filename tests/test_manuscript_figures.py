"""Manuscript image links resolve to tracked files and the fixture figure stays current."""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MANUSCRIPT = ROOT / "docs" / "manuscript"
IMAGE_LINK = re.compile(r"!\[[^\]]*\]\(([^)]+)\)")


def test_manuscript_image_links_resolve_to_tracked_files() -> None:
    failures: list[str] = []
    sections = sorted(MANUSCRIPT.glob("[0-9][0-9]_*.md"))
    assert sections
    for section in sections:
        for match in IMAGE_LINK.finditer(section.read_text(encoding="utf-8")):
            target = match.group(1).strip().split()[0].strip("<>")
            if target.startswith(("http://", "https://", "data:")):
                continue
            resolved = (section.parent / target).resolve()
            if not resolved.is_file() or not resolved.is_relative_to(ROOT.resolve()):
                failures.append(f"{section.name}: {target}")
    assert not failures, failures


def test_tracked_symbolic_figure_is_a_png() -> None:
    figure = MANUSCRIPT / "figures" / "symbolic_fixture.png"
    assert figure.is_file()
    assert figure.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


@pytest.mark.skipif(shutil.which("dot") is None, reason="Graphviz dot not installed")
def test_tracked_symbolic_figure_matches_fresh_render() -> None:
    result = subprocess.run(
        [sys.executable, "scripts/render_symbolic_fixture.py", "--check"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + "\n" + result.stderr

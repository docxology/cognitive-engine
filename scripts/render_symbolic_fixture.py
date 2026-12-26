#!/usr/bin/env python3
"""Render the deterministic symbolic fixture figure used by the manuscript."""

from __future__ import annotations

import argparse
import json
import runpy
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "docs" / "manuscript" / "figures" / "symbolic_fixture.png"


def build_png(output: Path) -> Path:
    dot = shutil.which("dot")
    if dot is None:
        raise SystemExit("Graphviz `dot` is required to regenerate the symbolic fixture figure")
    receipt = runpy.run_path(str(ROOT / "tests" / "test_symbolic_offline.py"))["symbolic_fixture"]()
    lines = [
        "digraph fixture {",
        'graph [bgcolor="white", fontname="DejaVu Sans", rankdir=TB, dpi=160];',
        'node [shape=box, style=rounded, fontname="DejaVu Sans"];',
        'edge [fontname="DejaVu Sans"];',
        'subgraph cluster_tree { label="Returned parse tree"; color="#557AA1";',
        f'root [label={json.dumps(receipt["tree_root"])}];',
    ]
    for index, sentence in enumerate(receipt["sentence_labels"]):
        lines.extend([f"s{index} [label={json.dumps(sentence)}];", f"root -> s{index};"])
        for offset, word in enumerate(receipt["word_labels"][2 * index:2 * index + 2]):
            lines.extend([f"w{index}_{offset} [label={json.dumps(word)}];",
                          f"s{index} -> w{index}_{offset};"])
    lines.extend(["}", 'subgraph cluster_bindings { label="Explicit binding graph"; color="#4C856B";'])
    for start, relation, finish in receipt["bindings"]:
        lines.append(f"{json.dumps(start)} -> {json.dumps(finish)} [label={json.dumps(relation)}];")
    lines.extend(["}", "}"])
    output.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([dot, "-Tpng", "-o", str(output)], input="\n".join(lines), text=True, check=True)
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--check", action="store_true", help="verify the tracked figure matches a fresh render")
    args = parser.parse_args()
    if args.check:
        with tempfile.TemporaryDirectory() as tmp:
            fresh = build_png(Path(tmp) / "fresh.png")
            if not args.output.is_file() or args.output.read_bytes() != fresh.read_bytes():
                raise SystemExit(f"tracked symbolic figure is stale: {args.output}")
        print(f"symbolic fixture figure is current: {args.output}")
        return 0
    build_png(args.output)
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

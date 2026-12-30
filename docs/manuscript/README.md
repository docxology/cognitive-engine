# Parse Trees and Typed Bindings in Cognitive Engine

The [abstract](00_abstract.md), [methods](02_methodology.md),
[results](03_results.md), [configuration](config.yaml), and
[bibliography](references.bib) live here. The [offline fixture](../../tests/test_symbolic_offline.py)
contains the inputs and assertions. The [earlier scope audit](../archive/manuscript_scope_audit.md)
is retained for historical context.

## Build the manuscript

Run these commands from the repository root with Git, uv, Graphviz (`dot`),
Pandoc, and XeLaTeX installed. Use a committed revision to reproduce the
reported evidence. The isolated source clone and render outputs stay under the
temporary directory printed at the end.

```bash
source=$(pwd -P)
commit=$(git rev-parse HEAD)
sandbox=$(mktemp -d)
template_checkout="$sandbox/template"
git clone https://github.com/docxology/template.git "$template_checkout"
git -C "$template_checkout" checkout --detach 87704feae0a4490ef7dad9c931d268e8c30273c2
mkdir -p "$template_checkout/projects/working"
git clone "$source" "$template_checkout/projects/working/cognitive-engine"
cd "$template_checkout/projects/working/cognitive-engine"
git checkout --detach "$commit"
printf '\n/output/\n' >> .git/info/exclude

uv run --no-project --python 3.12 --with 'networkx==3.7' \
  python -m unittest discover -s tests -p test_symbolic_offline.py -v
uv run --no-project --python 3.12 --with 'networkx==3.7' \
  python scripts/render_symbolic_fixture.py --check
mkdir -p output/figures
cp docs/manuscript/figures/symbolic_fixture.png output/figures/

cd "$template_checkout"
uv sync --locked
uv run --no-sync python scripts/pipeline/stage_03_render.py --project working/cognitive-engine
out="$template_checkout/projects/working/cognitive-engine/output"
mkdir -p "$out/web/figures"
cp "$out/figures/symbolic_fixture.png" "$out/web/figures/"
uv run --no-sync python scripts/pipeline/stage_04_validate.py --project working/cognitive-engine
printf '%s\n' "$template_checkout/projects/working/cognitive-engine/output"
```

The manuscript's canonical symbolic fixture figure is tracked at
`docs/manuscript/figures/symbolic_fixture.png` and is regenerated deterministically
by `scripts/render_symbolic_fixture.py` from `tests/test_symbolic_offline.py`
(use `--check` to detect drift). The pinned PDF renderer looks in
`output/figures/`. The HTML pages request the same PNG relative to
`output/web/`, so keep its `figures/` directory with the pages when sharing
them. The template `output/` tree contains the PDF in
`pdf/`, HTML in `web/`, and render and validation records in `reports/`. PDF and
HTML use the same source sections, tracked figure, and calculated fixture labels.

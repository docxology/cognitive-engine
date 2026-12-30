# Verification — cognitive-engine

Hybrid neuro-symbolic AI prototype pairing a fractal symbolic reasoner with memory, probabilistic, unipixel, pattern-mining, code-execution, and ethics/security modules.

Run these commands from a clean checkout. They validate repository tests, metadata, manuscript sources, and API documentation without network access unless a command explicitly says otherwise.

## Setup

```bash
python3 -m venv .venv && . .venv/bin/activate && python -m pip install -r requirements.txt && python -m pip install pytest pyyaml build packaging 'setuptools>=68' wheel
```

## Primary gate

```bash
python -m pytest tests/test_symbolic_offline.py tests/test_fallback_gradient.py tests/test_audit_remediation.py -q
```

## Additional repository gates

| Surface | Command |
| --- | --- |
| Source archive, wheel and editable metadata | `python -m pytest tests/test_packaging.py -q` |
| Offline example entry points | `python -m pytest tests/test_audit_remediation.py::ExampleSmokeTests -q` |
| Symbolic offline fixture (unittest) | `python -B -m unittest discover -s tests -p test_symbolic_offline.py -v` |
| Manuscript figure freshness | `uv run --no-project --python 3.12 --with 'networkx==3.7' python scripts/render_symbolic_fixture.py --check` |
| Neural fallback fixture | `python -B -m unittest discover -s tests -p test_fallback_gradient.py -v` |
| TypeScript/Jest suite (requires npm ci) | `npm ci && npm test` |

## Public-repository standard checks

These repository-local scripts check the metadata and documentation surfaces required by [repository-standard.md](repository-standard.md):

```bash
python scripts/check_versioning.py --root .
python scripts/check_manuscript.py --root . --render
python scripts/check_manuscript.py --root . --check-render
```

- API reference freshness: `python scripts/build_api_docs.py --root . --check`

## What each check proves

- `tests/test_packaging.py` builds a wheel from the source archive and installs an editable copy into a temporary target. It checks both metadata records against the README and dependency list without installing runtime dependencies. The build tools and pip must already be installed.
- `scripts/check_versioning.py` verifies that the version matches across the package metadata, `CITATION.cff`, and the newest versioned `CHANGELOG.md` heading.
- `scripts/check_manuscript.py` validates `docs/manuscript/config.yaml`, confirms every listed section exists and is non-empty, rejects unresolved `{{token}}`/`<<TOKEN>>` placeholders, and writes or verifies a deterministic SHA-256 render manifest under `output/manuscript/`.
- `scripts/build_api_docs.py --check` (where present) verifies that `docs/api/index.md` matches the generated AST-based source index.
- The repository test gates above cover the domain code and fixtures described in the linked guides.

Record exact command output when changing results, figures, or manuscript claims. Passing these checks establishes the documented structural and test properties; it is not a claim of scientific review.

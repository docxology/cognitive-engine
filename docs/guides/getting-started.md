# Getting started

Hybrid neuro-symbolic AI prototype pairing a fractal symbolic reasoner with memory, probabilistic, unipixel, pattern-mining, code-execution, and ethics/security modules.

## Setup

```bash
python3 -m venv .venv && . .venv/bin/activate && python -m pip install -r requirements.txt && python -m pip install pytest pyyaml
```

## First checks

```bash
python -m pytest tests/test_symbolic_offline.py tests/test_fallback_gradient.py tests/test_audit_remediation.py -q
```

Read [../verification.md](../verification.md) for every gate and what it proves, [../repository-standard.md](../repository-standard.md) for the repository contract, and the [documentation index](../documentation-index.md) for all documents.

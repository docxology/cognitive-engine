# Testing

The test suite is part of the tracked source and should run offline with real files or deterministic fixtures.

```bash
python3 -m venv .venv && . .venv/bin/activate && python -m pip install -r requirements.txt && python -m pip install pytest pyyaml
python -m pytest tests/test_symbolic_offline.py tests/test_fallback_gradient.py tests/test_audit_remediation.py -q
```

## Related gates

```bash
python -B -m unittest discover -s tests -p test_symbolic_offline.py -v
python -B -m unittest discover -s tests -p test_fallback_gradient.py -v
npm ci && npm test
```

See [../verification.md](../verification.md) for expected scope and
[../manuscript/README.md](../manuscript/README.md) for manuscript checks.

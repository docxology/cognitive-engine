# Versioning and releases

Use calendar versions (YYYY.M.D) for new development. The Python package
and the TypeScript test harness share the same version. Cite development
checkouts by commit and keep the [1.0.0 snapshot](../releases/v1.0.0.md)
under its original version and date.

The version must agree in `pyproject.toml` (or the package manifest), the package `__version__` when present, `CITATION.cff`, and the newest versioned `CHANGELOG.md` heading:

```bash
python scripts/check_versioning.py --root .
```

Keep an `Unreleased` section in `CHANGELOG.md`. Before a release, run the checks in [../verification.md](../verification.md), update the release note under `docs/releases/`, and tag only with maintainer authorization. Never move or delete tags or minted DOIs; DOI/Zenodo actions require explicit maintainer approval.

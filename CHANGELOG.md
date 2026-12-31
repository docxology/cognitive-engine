# Changelog

All notable changes to `cognitive-engine` are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the version scheme
declared in `pyproject.toml`.

## [Unreleased]

### Fixed

- Check for Cursor AppImage directories before skipping virtual environment setup. Ordinary files with a matching name no longer trigger Cursor mode.

## [2026.12.29] (planned)

### Changed

- Use calendar versions for the Python package and the TypeScript test
  harness. The 1.0.0 snapshot keeps its original version and date.

### Fixed

- Source distributions, wheels and editable installs now use one metadata
  declaration with the README and the dependencies from `requirements.txt`.
- The reasoning, pattern finding, multi-agent and advanced integration
  examples now run with local clients and the implemented engine APIs.

## [1.0.0] - 2026-12-26

### Added

- Public-repository standard surfaces: `docs/` documentation tree, task guides,
  manuscript configuration alignment, API reference, verification guide,
  citation/release metadata, and repository-local standard check scripts.
- Continuous integration standard-compliance checks alongside the project's own
  test gates.

# Installation

[pyproject.toml](../pyproject.toml) declares the package metadata and asks
setuptools to read [requirements.txt](../requirements.txt) for dependencies.
[setup.py](../setup.py) is a compatibility entry point. Use Python 3.11 or
newer and run `python -m pip install -e .` from the checkout for an editable
installation. The TypeScript fixture scripts are declared separately in
[package.json](../package.json).

To check the source distribution, run `uv build --sdist` from the checkout,
then run `uv build --wheel dist/*.tar.gz` with one source archive in `dist/`.
The wheel build reads the dependencies from the archive.

The standalone symbolic check needs Python and NetworkX. From the
repository root, use uv to run the checked-in implementation against
fixed inputs:

```bash
uv run --no-project --python 3.15.2 --with 'networkx==3.7' \
  python -m unittest discover -s tests -p test_symbolic_offline.py -v
```

The three fixture tests pass on CPython 3.14.10 and 3.15.2 with NetworkX
3.7. Both runtimes reproduce the fixture JSON and diagram byte for byte.
Use `--python 3.14.10` to repeat the same check on Python 3.14.

The test loads the fixed source files for the symbolic modules directly.
The package initializer imports the broader hybrid stack, including model
and service adapters. The focused test uses only the symbolic files and
does not initialize the composition layer.

See the [quick start](quickstart.md) to interpret the results.

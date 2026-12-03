# Offline API guide maintenance

The [reader guide](README.md) covers the symbolic interfaces exercised by the
[fixed local fixture](../../tests/test_symbolic_offline.py). Check names,
arguments, and return values against [core](../../cognitive_engine/fractal/core.py),
[binding](../../cognitive_engine/fractal/binding.py), and
[templates](../../cognitive_engine/fractal/templates.py).

Use the [local verification command](../quickstart.md) for changes to these
examples. Compare node names, relation order, and counts using the fixture.
Node identifiers are generated at runtime. The
[manuscript methods](../manuscript/02_methodology.md) describe the published
fixture scope.

Keep the entry in the [documentation hub](../README.md) and the
[Fractal index anchor](index.md#fractal-system) aligned with the reader guide.

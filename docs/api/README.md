# Offline symbolic API

Use these Python entry points with the [fixed offline fixture](../../tests/test_symbolic_offline.py).

| Interface | Contract checked by the fixture |
| --- | --- |
| [`FractalSystem.parse`](../../cognitive_engine/fractal/core.py) | Returns a nested root, sentence, and word representation. The fixture also checks the size of the separate graph index. |
| [`BindingMechanism.create_binding` and `reason_with_bindings`](../../cognitive_engine/fractal/binding.py) | Bind registered roots and return the endpoint IDs reached by following the supplied relation order. |
| [`Template.instantiate`](../../cognitive_engine/fractal/templates.py) | Substitutes parameters and returns a map from template node IDs to instantiated node IDs. The fixture reads the resulting root name. |

The [Fractal guide](../fractal.md) explains the tree and graph structures. Use
the [worked exercises](../examples/README.md) to compare the fixture outputs,
and the [Fractal entry in the API index](index.md#fractal-system) for the
package-level example.

From the repository root, use CPython 3.12 with NetworkX 3.7 installed in the
active environment, as described in [Installation](../installation.md).

```sh
python -B -m unittest discover -s tests -p test_symbolic_offline.py -v
```

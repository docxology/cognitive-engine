# Offline symbolic examples

These examples use fixed inputs from the [local fixture](../../tests/test_symbolic_offline.py).

| Exercise | Expected result |
| --- | --- |
| Count the rooted tree for `Oak shelf. Clay jar` | `TextRoot`, two sentence nodes, and four word nodes give seven returned nodes. The parser index records one node and zero edges. |
| Follow `Intake` → `Shelf` → `Archive` | `stores_in` followed by `catalogued_in` yields `Archive`. Reversing the relation order yields an empty endpoint list. |
| Instantiate the root template | Substituting `Catalog` for `$title` gives the root label `Catalog`. |

## Verify the fixture

From the repository root, use CPython 3.12 with NetworkX 3.7 already installed
in the active environment.

```sh
python -B -m unittest discover -s tests -p test_symbolic_offline.py -v
```

The command runs three checks against the fixed local symbolic modules. The
[manuscript methods](../manuscript/02_methodology.md) describe the same fixture.
See the [lesson sequence](../curriculum/README.md) for study order and the
[example gallery](index.md) for the broader index.

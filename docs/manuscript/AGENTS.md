# Agent guide for the Cognitive Engine manuscript

Start with the [manuscript index](README.md) and [parent docs guide](../AGENTS.md).
Preserve the numbered section order and keep the [methods](02_methodology.md),
[results](03_results.md), [reproducibility notes](05_reproducibility.md), and
[bibliography](references.bib) aligned with the [publication configuration](config.yaml).

Use the [standalone symbolic fixture](../../tests/test_symbolic_offline.py) to
verify claims about the parse tree, directed bindings, and root label substitution.
Keep the returned tree and the registered graph distinct in the text and figure.
Follow the [manuscript build recipe](README.md#build-the-manuscript) to produce
the fixture JSON and Graphviz PNG before rendering the PDF and HTML. Check
the figure and fixture counts in both formats and review the validation report
under `output/reports/`.

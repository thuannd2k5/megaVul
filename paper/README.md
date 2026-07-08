# Paper sources (anonymized, IEEE conference format)

`main.tex` is the LaTeX source for the paper, set in `IEEEtran` (conference
mode). `IEEEtran.cls` and `IEEEtran.bst` are bundled so it compiles offline;
on Overleaf they are already available and the bundled copies can be ignored.

```bash
pdflatex main.tex && pdflatex main.tex     # two passes resolve refs
```

This is a **pre-results draft**: numeric cells marked *TBM* and the confusion
matrix figure are filled from the evaluation pipeline (`src/evaluate.py`,
`scripts/collect_results.py`) after the experiments are run.

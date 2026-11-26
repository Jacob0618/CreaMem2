# Supplementary material

This directory is preserved from the July release. The November code-maintenance
update does not regenerate or revise the submitted PDF/TeX. Consult
`../docs/CONTINUING_EXPERIMENTS.md` and the current benchmark READMEs for known
reference-versus-historical implementation differences before revising the paper.

`supplement.tex` is a standalone anonymous AAAI-27 supplementary document. It
uses the official `aaai2027.sty` file, which must be placed in this directory or
made visible through the TeX search path before compilation.

From this directory:

```bash
latexmk -pdf -interaction=nonstopmode -halt-on-error supplement.tex
```

The document records the released LongMemEval-s and MemEye protocol settings,
prompt text, environment, commands, and reproducibility-checklist mapping. It
does not contain datasets, credentials, caches, or new experimental claims.

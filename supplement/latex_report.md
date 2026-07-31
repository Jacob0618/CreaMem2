# LaTeX build report

- Entry point: `supplement.tex`
- Template: AAAI 2027 (`aaai2027.sty`, `aaai2027.bst`)
- Engine: pdfLaTeX 1.40.29
- Build: two consecutive `pdflatex -interaction=nonstopmode -halt-on-error` passes
- Status: successful
- Output: `supplement.pdf` (5 pages, US Letter)
- Undefined references or citations: 0
- Overfull horizontal boxes: 0
- Output-routine warning: 1 overfull vertical box (29.83 pt) caused by the
  first-page AAAI two-column layout while a full-width table is queued for the
  next page; the rendered pages show no clipped or overlapping content
- LaTeX errors: 0
- Remaining warnings: 7 underfull horizontal boxes and 4 underfull vertical
  boxes caused by wrapped monospaced prompt text and column balancing; these do
  not clip or overlap content

All five pages were rendered to PNG and inspected at 110 dpi. Prompt blocks use
9 pt text, wrap within their columns, and remain intact rather than splitting
across pages. The combined supplementary-results table and all headings remain
inside the text area, and no text, rule, or footer is clipped or overlapped.

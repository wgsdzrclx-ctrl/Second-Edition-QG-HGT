# LaTeX source

This folder is the standalone source project for the English conference PDF.

## Files

- `main.tex`: document class, packages, title, author information, and document entry point.
- `manuscript.tex`: complete English paper, numbered equations, seven numbered experimental tables, one unnumbered process-relation table, figure captions, and twelve bibliography entries.
- `figures/`: four PNG assets copied without alteration from the 29 November 2026 review.
- `IEEEtran.cls`: unmodified IEEEtran 1.8b conference class.
- `balance.sty`: unmodified last-page column-balancing package.
- `Makefile`: two-pass build command.

## Compile

Use pdfLaTeX with a standard TeX Live or MiKTeX installation:

```bash
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
```

Alternatively, run `make`. The result is `main.pdf`. No BibTeX or Biber step is needed because the complete bibliography is included in `manuscript.tex`. All figure paths are relative to this folder. Standard packages used are `inputenc`, `amsmath`, `amssymb`, `graphicx`, `booktabs`, `array`, `url`, and `hyperref`; the two layout files listed above are bundled.

For an online editor, upload the contents of this folder or `latex_source.zip`, choose `main.tex` as the main document, and select pdfLaTeX. This is a general conference layout, not an assertion of compliance with an identified venue's submission rules.

## Third-party layout files

`IEEEtran.cls` and `balance.sty` are copied without modification from TeX Live packages. Their copyright, attribution, and LaTeX Project Public License notices are retained in the files. IEEEtran information: <https://ctan.org/pkg/ieeetran>. The `balance` package belongs to `preprint`: <https://ctan.org/pkg/preprint>. These files only control layout and contribute no scientific content to the manuscript.

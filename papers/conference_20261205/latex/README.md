# Standalone LaTeX project

This folder builds both the concise conference paper and its supporting supplement.

- `main.tex`: main-paper entry point; includes `manuscript.tex`.
- `supplementary.tex`: supplement entry point; includes `supplementary_body.tex`.
- `figures/`: two unchanged validation figures and one robustness figure redrawn from the retained models’ original five-seed test records.
- `IEEEtran.cls`, `balance.sty`, and `placeins.sty`: unmodified layout support files, with their original notices retained.

Compile with pdfLaTeX twice for each document:

```bash
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error supplementary.tex
pdflatex -interaction=nonstopmode -halt-on-error supplementary.tex
```

Alternatively, run `make`. The outputs are `main.pdf` and `supplementary.pdf`. No bibliography processor is required; the main-paper bibliography is included in `manuscript.tex`. Reference numbers in the supplement refer to the main paper. Figures and tables in the supplement use S-prefixed numbering.

The project uses standard LaTeX packages `inputenc`, `amsmath`, `amssymb`, `graphicx`, `booktabs`, `array`, `url`, and `hyperref`. All figure paths are relative to this folder. The source ZIP can be uploaded to an online editor; select `main.tex` or `supplementary.tex` as the main document and pdfLaTeX as the compiler.

The bundled layout files are copied unchanged from TeX Live. Their licenses and attribution remain in the file headers. Package information: <https://ctan.org/pkg/ieeetran>, <https://ctan.org/pkg/preprint>, and <https://ctan.org/pkg/placeins>. They supply layout only, not scientific content.

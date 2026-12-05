# Revised conference paper — 5 December 2026

This revision removes main-paper Tables IV and V and all LGF-MLTG experimental comparisons from the main paper and supplement. The abstract, introduction, protocol description, results, and conclusion now describe the retained comparisons. Native HGT and the QC backbone without modules provide distinct controls; the latter isolates the joint-module contribution.

- [Main paper PDF](manuscript.pdf) and [editable Word](manuscript.docx)
- [Supplement PDF](supplementary.pdf) and [editable Word](supplementary.docx)
- [Standalone LaTeX folder](latex/README.md) and [source archive](latex_source.zip)
- [Verification report](verification.json)

The main paper is four pages with three experimental tables and one figure. The supplement is three pages with four tables and two figures. LGF-MLTG rows, implementation details, comparisons, and reference are removed. The supplementary summary chart is omitted because it duplicated the main tables. The robustness figure is redrawn from the retained models' original five-seed test records; table emphasis is recalculated over the displayed rows. No retained measurements are changed and no new experiments are run.

The previous [December 2 conference paper](../conference_20261202/README.md) and [November 29 review](../revision_20261129/README.md) remain archived. This revision changes the comparison scope; its rankings apply to the retained models. Supplementary diagnostics retain false-alarm and reliability qualifications.

## Rebuild

`prepare_manuscript.py` reads the archived December 2 manuscript and original local test records, writes the revised Markdown, and regenerates the robustness plot. The source records are listed by hash in `evidence/`. They remain in the local experiment archive and are not bundled here.

```bash
python prepare_manuscript.py
python build_documents.py
python build_documents.py --supplement
make -C latex
cp latex/main.pdf manuscript.pdf
cp latex/supplementary.pdf supplementary.pdf
python verify_documents.py
```

The Python workflow needs Matplotlib, Markdown, BeautifulSoup, lxml, python-docx, Pandoc, and pdfLaTeX. The standalone LaTeX folder compiles without Python or the original experiment records. The Word documents contain native editable text, tables, and equations; Word pagination can differ from the PDF.

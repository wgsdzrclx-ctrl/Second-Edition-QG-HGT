# English conference manuscript — 1 December 2026

This version uses the **29 November 2026 review manuscript as its sole scientific content and numerical basis**. The earlier conference PDF was used only to identify the conference structure and two-column presentation. Its historical results, equations, and conclusions were not imported.

## Deliverables

- [Conference PDF](manuscript.pdf): 9 pages, compiled from the included LaTeX project.
- [Editable Word manuscript](manuscript.docx): two-column text, full-width tables and figures, native editable equations, and embedded images. Word and LaTeX paginate differently.
- [Separate LaTeX source folder](latex/README.md): `main.tex`, `manuscript.tex`, four original figures, and the unmodified layout support files.
- [LaTeX source ZIP](latex_source.zip): a standalone source package suitable for uploading to a LaTeX editor; select `main.tex` as the main document and pdfLaTeX as the compiler.
- [Readable English source](manuscript.md).
- [Verification report](verification.json).

The original [29 November review](../revision_20261129/README.md) remains unchanged.

## Editorial changes

The abstract, introduction, contribution statements, transitions, and conclusion were written directly in English for the conference version. The paper follows Introduction, Proposed Method, Experiments and Discussion, Conclusions, and References. Review-status notes and revision-history phrasing were removed from the manuscript; reproducibility information and implementation limitations were retained. Eight equation groups formalize statements already present in the review. This is a general IEEE-style conference layout, with no conference-specific page cap or anonymous-review requirement applied.

All seven experimental tables, the process-relation table, four figure assets, twelve references, and the original author order and affiliation are retained. In particular, the manuscript preserves the P1 advantage of adapted LGF-MLTG, the P2 mean advantages of QC-HGT, the distinction between representation gains and same-backbone module gains, the unsuccessful standalone-module comparisons, high false-alarm rates, training-cost limitations, and the qualifications on external-model adaptations. Validation and test results remain separate, and Accuracy is not substituted for Macro-F1.

## Validation and evidence

The verification checks all 289 table cells, including mean/SD pairs, against the review and the rendered PDF and Word file. Table bold marks are unchanged. SHA256 checks confirm that the four figure assets and all 17 files in the original review directory remain unchanged. The Word file contains eight native display-equation groups and four embedded images. The LaTeX source contains eight numbered equation groups and twelve bibliography entries. Paragraph anchors check for accidental loss during conversion.

The PDF and a separate temporary rendering of the Word document were visually checked, including author lines, equations, table widths, captions, and the last page. The LaTeX compilation completed without overfull boxes or undefined references. The previous numerical audit is retained in `evidence/`; the present task did not rerun experiments or recompute the underlying predictions.

## Rebuilding

The LaTeX project is independently editable and does not require the Python scripts or original review directory to compile. See [the source instructions](latex/README.md).

The following optional editorial pipeline regenerates the English source and both document sources from the preserved review. It requires Python packages `markdown`, `beautifulsoup4`, `lxml`, and `python-docx`, plus Pandoc and a LaTeX installation:

```bash
python prepare_manuscript.py
python build_documents.py
make -C latex
cp latex/main.pdf manuscript.pdf
python verify_documents.py
```

Run these commands from this directory. `prepare_manuscript.py` overwrites `manuscript.md`; `build_documents.py` overwrites the Word file and the two generated `.tex` files. If editing those generated documents directly, do not rerun their generating step unless the edits are also incorporated into the corresponding script. The original review is only read.

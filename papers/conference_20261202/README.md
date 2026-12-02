# Concise English conference revision — 2 December 2026

The manuscript has been rewritten directly in English using the organization illustrated in `docs/论文写作技巧.docx`. Its scientific basis remains the unchanged 29 November 2026 review. The example document supplies writing guidance only; none of its methods, numerical findings, or superiority claims are imported.

## Deliverables

- [Main paper PDF](manuscript.pdf): **5 pages**, IEEE-style two-column layout.
- [Editable main paper](manuscript.docx): native text, tables, and six display-equation groups.
- [Supplement PDF](supplementary.pdf): **4 pages**, containing implementation details and retained diagnostic results.
- [Editable supplement](supplementary.docx).
- [Standalone LaTeX source folder](latex/README.md) and [source ZIP](latex_source.zip), covering both documents.
- [Writing structure and editorial decisions, in Chinese](写作结构与修改说明.md).
- [Content verification](verification.json) and [layout verification](layout_verification.json).

Word pagination differs from the LaTeX PDFs. The previous [9-page conference version](../conference_20261201/README.md) and [29 November review](../revision_20261129/README.md) are preserved unchanged.

## Writing changes

The 181-word abstract follows background/problem, purpose, core design, evaluation, and findings. The introduction moves from the application and relevant work to a specific modeling gap, the proposed response, and two supported contributions. Methods follow the information flow; results distinguish complete-system comparisons, same-backbone ablations, and input changes.

Repeated disclaimers, revision history, and operational details have been consolidated or moved to the supplement. The main paper retains the protocol-dependent ranking, unsuccessful standalone-module comparisons, false-alarm rates, training cost, adaptation limitations, and the scope of statistical inference. A negative result is not removed merely because it weakens a favorable interpretation.

Using the same count for both versions, prose decreases from 4,447 to 2,345 words (about 47.3%). This count includes headings and captions and excludes table cells, display equations, and references. The main paper has five experimental tables and one figure. Four supplemental tables and three supplemental figures retain the remaining evidence. All eight original tables are preserved across the two documents; the small main-paper diagnostic table duplicates an exact subset of the full P2 diagnostic table.

## Validation

The audit checks all main/supplement table cells against the review and both rendered formats, unchanged table bold marks, four figure SHA256 values, twelve unchanged reference entries, six editable Word equation groups, prose anchors, and the original-file snapshots. No experiments were rerun. Existing reports of the 80-task numerical audit remain in `evidence/`.

LaTeX builds have no overfull boxes or undefined references. The main and supplement PDFs and a temporary Word rendering were checked for layout and mathematical presentation. The source archive was compiled separately to check that it does not depend on the original review directory.

## Rebuild

For PDF-only editing, work directly in `latex/`; see its README. The optional editorial pipeline requires Pandoc and Python packages `markdown`, `beautifulsoup4`, `lxml`, and `python-docx`:

```bash
python prepare_manuscript.py
python build_documents.py
python build_documents.py --supplement
make -C latex
cp latex/main.pdf manuscript.pdf
cp latex/supplementary.pdf supplementary.pdf
python verify_documents.py
```

Run from this directory. The preparation step overwrites both Markdown drafts; the build steps overwrite their generated Word and LaTeX files. Keep direct edits in the corresponding generation script if rerunning the pipeline. `verify_documents.py` also checks the supplied writing-guide document and the two preserved source directories. The standalone LaTeX project itself requires none of those external files.

The five-page layout is an editorial target, not a statement of compliance with a named conference. Page limits and supplement eligibility remain venue-specific.

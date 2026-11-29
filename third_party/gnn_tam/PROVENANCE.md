# GNN-TAM source provenance

- Upstream: https://github.com/AIRI-Institute/gnn-tam
- Pinned revision: `ddbe6af03b69677a8bf7084895dbdadeaa22cb57`
- Retrieved: 2026-11-28
- License: MIT; original copyright and permission notice in `LICENSE`.
- Copied files: `gnn.py`, `gsl.py`, `common_types.py`, `README.md`, `LICENSE`.
- Local changes: two imports in `gnn.py` made package-relative; terminal newline formatting normalized; `__init__.py` added. Model operations are unchanged.
- Only the directed, one-GNN, no-top-k, zero-additional-node configuration is used. Other upstream branches are preserved but untested here.
- Adaptation and training protocol: `docs/recent_comparison_20261128.md` and `configs/recent_comparison.yaml` in the project root.

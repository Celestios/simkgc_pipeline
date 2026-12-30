# simkgc_pipeline — Centrode semantic model

On-device bilingual (fa/en) semantic engine for Centrode: relation-label
suggestion, next-node autocomplete, graph linting, tagging, dynamic text
embedding. Output requirements are constant; architecture is measured
against the bar below.

## Current system: v1.2 (≈32 MB, CPU-measured prototype)

Concept cache (48,917×256 int8) + bina static encoder + ridge map + MLP
relation head/gate/stacker + residual retrieval. No RelationalCore unless
a candidate beats the full bar at ≤32 MB.

| metric | v1.2 bar |
|---|---|
| Relation MRR / top-5 (fixed concept-disjoint test) | 0.6154 / 0.819 |
| Manual fa-core MRR | 0.382 |
| B-title / seed MRR | 0.152 / 0.381 |
| Gate AUROC (pooled NONE) | 0.7017 |
| Autocomplete Hits@10 (full cache) | 0.195 |

Machine-readable bar + fixture hashes: `eval/baselines.json`.
Architecture and interface contracts: `docs/architecture.md`.
Eval discipline: `docs/eval-protocol.md`.
Before any Kaggle GPU run: `docs/kaggle-audit-checklist.md`.

## Legacy

The MiniLM chimera trainers/export in `src/` and `simkgc_kaggle.py` are
quarantined legacy (see `docs/legacy-chimera.md`): kept for reference,
not the shipping path. Secrets are environment/Kaggle-Secrets only —
never CLI args, shell strings, kernel source, or logs.

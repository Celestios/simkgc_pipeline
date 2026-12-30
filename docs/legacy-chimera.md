# Legacy chimera — quarantined

The MiniLM-L12 chimera (TextEmbedder layers 1–8, RelationalCore layers
9–12, BGE-M3 distillation) is legacy. It stays in the repo, read-only in
intent, until v2 artifacts reproduce; deletion needs explicit confirmation.
The spec was written after this code failed and is preferred over it.

Why quarantined (2026-12-29 audit + baseline benchmark):

- Two incompatible models share layers 9–12 (vector-mode RelationalCore vs
  highway text mode); one stage's components are dead either way.
- Export ships one tower, not two; no RelationalCore ONNX; relation rows
  are mean displacements — the approach the spec says failed.
- Baseline on the fixed test: displacement MRR 0.387, no abstention
  separation, autocomplete Dart rank 24,025/48,917. The concept cache
  itself is genuinely good and is kept in system v1.2.
- Eval could not support the spec's Hits@5 100% / MRR 0.917 claims
  (row-level splits, in-batch metrics, reused validation).

A RelationalCore revival is a new proposal against the v1.2 bar
(`eval/baselines.json`), not a migration step. Note the relation-order
bug: train_core insertion order vs export sorted order differ at all 59
positions; fix before any revival.

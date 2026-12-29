# Eval protocol

Gate for every claim in this repo. No in-batch-only metrics, no
reused-validation checkpoint picking, no synthetic triples in test.

## Split discipline

- Concept-disjoint split (hash of concept), split **before** inverse
  synthesis; inverses generated inside partitions only; zero concept
  overlap verified.
- Report fa / en / cross-lingual slices separately.
- Include random NONE, hard NONE (near-neighbour pairs, no known
  relation), and direction-reversal probes.
- Fixed test: 3,244 related (en 2,694 / fa 550) + 811 random NONE +
  811 hard NONE. Fixtures in `eval/fixtures/` are versioned and hashed
  in `eval/baselines.json`.

## Bar and ship criteria (system v1.2)

Relation MRR 0.6154 / top-5 0.819, manual fa-core 0.382, B-title 0.152,
seed 0.381, gate AUROC 0.7017, autocomplete Hits@10 0.195, ≤32 MB total.

Ship only if: test MRR ≥ bar−0.002, manual slice gains, gate AUROC ≥
bar−0.004, size ≤32 MB. Selection on validation+manual; test touched once.
Any Kaggle-trained candidate is evaluated by this harness locally before
any HF upload.

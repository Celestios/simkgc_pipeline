# Architecture — system v1.2 (2026-12-29)

Measured CPU prototype, not yet shipped as artifacts. Total ≈32 MB
(vs 148.6 MB legacy HF set). No RelationalCore: a candidate must beat the
full bar in `eval/baselines.json` at ≤32 MB before it replaces any part.

## Components

| component | role |
|---|---|
| Concept cache (48,917×256 int8 CKGE + dict, 13.4 MB) | known-concept vectors, NN/tagging, autocomplete scan space |
| bina static encoder + tokenizer (13.6 MB) | unseen-text embedding (replaces 135 MB ONNX+tokenizer) |
| Ridge+bias encoder map (0.26 MB) | bina vectors → cache space |
| Relation head MLP 1024→768→53 (3.1 MB) | relation suggestion over [vA, vB, vA−vB, vA⊙vB]; 52 relations + NONE |
| Gate MLP + fits heads + stacker (~1.1 MB) | calibrated P(related), pooled AUROC 0.7017 |
| Residual retrieval MLP (0.6 MB) | autocomplete tail prediction over full cache |

Canonical relation order is **sorted keys everywhere**, asserted at import
and in artifact metadata. 7 of 59 ontology relations have no training data
source and are never suggested (AdjacentTo, ContainsLocation, HasSubfield,
LocatedIn, MotivatedBy, Motivates, SubfieldOf).

## Interface contracts

- `embed(text) -> vec256`: cache lookup (casefold/whitespace normalized),
  else bina→ridge+bias→L2-normalize; returns `source ∈ {cache, bina}` and a
  zero-vector flag. Never emit a zero vector into the head.
- `suggest(head, tail, k=5)`: top-k relations with probabilities (NONE
  excluded from ranking, reported as `p_none`) plus `p_related` from the
  stacker. UI shows top-5, never auto-applies; `p_related < 0.5` is a
  "probably unrelated" ranking aid, not a hard gate.
- `complete(head, relation, k=10)`: ranked concepts from residual retrieval
  scanned over the cache, head excluded. Suggestions, not completions
  (Hits@10 ≈ 0.20).
- `lint(head, relation, tail)`: forward vs inverse head probability plus
  `p_related`; thresholds provisional until a real lint test set exists.
- `neighbours(text, k=10)`: cache cosine scan with lexical-duplicate filter.

## Known failures

Abstention has no high-precision operating point; seed/manual slices
(MRR ≈0.38) lag the fixed test (0.6154); Flutter+DependsOn→Dart ranks
~1,933; bina loses to the legacy ONNX encoder on truly unseen concepts
(−0.129 MRR on that subset) but wins on phrase-ified titles and is ~60×
faster. Full numbers: `eval/baselines.json`, `docs/eval-protocol.md`.

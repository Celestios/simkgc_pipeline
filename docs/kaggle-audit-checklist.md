# Kaggle audit checklist

GPUs are not free or unlimited. Every run needs a written pre-flight in
the PR/commit: hypothesis, expected gain vs the v1.2 bar
(`eval/baselines.json`), GPU-hour estimate, kill criteria.

- [ ] fp16/autocast actually wired (legacy chimera: config said true, code off)
- [ ] Batch/memory sized for T4 with headroom; sequence length justified
- [ ] Per-component LRs (from-scratch parts ≠ BERT fine-tune LR)
- [ ] False-negative masking (duplicate/multiple valid tails, fa/en equivalents)
- [ ] Concept-disjoint split loaded from persisted file; inverses inside partitions
- [ ] Relation order = sorted, asserted; label coverage table printed (orphans named)
- [ ] ConceptNet weights parsed + drop counters logged (legacy: never parsed)
- [ ] Seeds set everywhere; resume restores optimizer/scheduler/best-metric
- [ ] Secrets via environment/Kaggle Secrets only; never in argv, shell
      strings, pushed kernel source, or logs; log redaction dry-run verified
- [ ] Checkpoint provenance: data hash, config hash, git SHA, pooling/projector saved
- [ ] CPU/tiny-slice dry-run first; max GPU-hours stated
- [ ] Account chosen (`shahinid` secret vs `khodaverdishahin` kernel-metadata)
- [ ] Post-run: local eval vs bar before any HF upload

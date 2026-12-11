# ARIS research record

The research and revisions followed selected Codex-hosted components of [ARIS at ae2e4ae](https://github.com/wanshuiyin/Auto-claude-code-research-in-sleep/tree/ae2e4ae49d12ed8cce01f4927c43c7ade97271df/skills/skills-codex). Numerical results come from trained models and archived predictions.

| Research decision | Evidence left in the repository |
| --- | --- |
| Exclude the earlier OptDigits exploratory paper from prospective confirmation. Fix new MNIST/USPS endpoints, controls, budget and inference before testing. | [Public first-stage plan](../PROTOCOL.md), [commit](https://github.com/wnby/digit-blur-transfer/commit/ac01f832ba48b98970aa2fcae6c04174ff4e226a) |
| Evaluate paired gains, the direct Fourier predecessor, boundary changes, quantization and failure of calibration under a mixed pool. | [All scores](../analysis/results/accuracy.csv), [primary counts per seed](../analysis/results/primary_seeds.csv) |
| Fix one response to that failure before evaluating a new character benchmark. Keep MNIST/USPS follow-up outcomes exploratory. | [Second-stage plan](../FOLLOWUP.md), [commit](https://github.com/wnby/digit-blur-transfer/commit/bc4b6c747160418ecaa3f2cacf0ee89c43f04d50) |
| Check competing explanations and revise claims. | [Fixed blocks of 64](../extension/results/homogeneous_blocks_summary.csv), [fourfold training comparison](../long_budget/results/budget_comparison.csv), [rounding cross-moments](../noise_diagnostic/cross_moment.csv) |
| Check all headline numbers against results before submission. | [ARIS precheck](evidence_precheck.json) and [independent CPU implementation audit](../independent/primary_audit.json) |

The ARIS paper plan linked primary claims to their endpoints, with other comparisons identified as descriptive. A fresh-context same-family mathematical reviewer checked both derivations, the nearest-neighbor split, neighbor ranking and the follow-up bootstrap. The text was revised to limit the non-identifiability statement to a single frequency and to distinguish an exact single-image focus property from ordering different characters. The reviewer also checked the rounding residual against the signal; that training-only diagnostic is reported in the appendix.

A separate same-family manuscript audit checked numerical thresholds, tables, plot sources and the order of the public protocols. Revisions distinguish the two primary stages, specify the DC and pixel treatments, and add the fixed-size homogeneous comparison and fourfold-budget table. The 4× controls changed the MNIST comparison with supervised augmentation; the primary comparisons with unchanged weights were retained. Neither review constitutes external peer review.

To rerun the ARIS numerical-presence check, clone the pinned ARIS revision and run `python workflow/audit_evidence.py --checker /path/to/ARIS/tools/evidence_check.py`. This checks 15 values from the three primary contrasts. The separate prediction audits check what those values represent.

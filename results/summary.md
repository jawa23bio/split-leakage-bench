# Results summary

## Q2. Test performance by split

| split | seeds | test windows | single-model AUROC | single-model AUPRC | ensemble AUROC | ensemble AUPRC | Brier | ECE |
|---|---|---|---|---|---|---|---|---|
| random | 5 | 11856 (50% positive) | 0.951 ± 0.001 | 0.962 ± 0.001 | 0.955 | 0.965 | 0.075 | 0.024 |
| chrom | 5 | 10141 (46% positive) | 0.955 ± 0.001 | 0.959 ± 0.000 | 0.958 | 0.962 | 0.070 | 0.020 |
| homology | 5 | 11856 (45% positive) | 0.955 ± 0.002 | 0.958 ± 0.001 | 0.959 | 0.962 | 0.070 | 0.028 |

Single-model columns are mean ± SD over seeds. AUPRC depends on the share of positives, so compare it across splits only where that share is similar.

## Q3. Leaked vs clean test windows (ensemble, similarity threshold 0.3)

| split | subset | windows | positives | negatives | AUROC | mean error on positives | mean error on negatives |
|---|---|---|---|---|---|---|---|
| random | all | 11856 | 5928 | 5928 | 0.955 | 0.138 | 0.183 |
| random | clean (< 0.3) | 11519 | 5810 | 5709 | 0.954 | 0.139 | 0.185 |
| random | leaked (>= 0.3) | 337 | 118 | 219 | 0.989 | 0.095 | 0.126 |
| chrom | all | 10141 | 4627 | 5514 | 0.958 | 0.157 | 0.146 |
| chrom | clean (< 0.3) | 9906 | 4575 | 5331 | 0.957 | 0.158 | 0.148 |
| chrom | leaked (>= 0.3) | 235 | 52 | 183 | 0.996 | 0.093 | 0.085 |
| homology | all | 11856 | 5315 | 6541 | 0.959 | 0.180 | 0.135 |
| homology | clean (< 0.3) | 11856 | 5315 | 6541 | 0.959 | 0.180 | 0.135 |
| homology | leaked (>= 0.3) | 0 | 0 | 0 | n/a | n/a | n/a |

Mean error is |label - probability|. AUROC is n/a when a subset has fewer than 10 positives or negatives.

## Q4. Does ensemble spread track error?

| split | wrong calls | Spearman(spread, error) | mean spread, right calls | mean spread, wrong calls | wrong-call AUROC, spread | wrong-call AUROC, mean prediction only |
|---|---|---|---|---|---|---|
| random | 9.8% | 0.906 | 0.0463 | 0.1067 | 0.793 | 0.829 |
| chrom | 8.8% | 0.897 | 0.0432 | 0.0997 | 0.784 | 0.820 |
| homology | 9.0% | 0.880 | 0.0461 | 0.1020 | 0.783 | 0.829 |

Spread is the SD of the seeds' probabilities; a call is wrong when the ensemble mean falls on the wrong side of 0.5. The last two columns ask how well each uncertainty score ranks wrong calls above right ones (0.5 = chance). The final column uses only the mean prediction's closeness to 0.5, so it is the bar the ensemble has to clear. n/a means fewer than 10 wrong (or right) calls.

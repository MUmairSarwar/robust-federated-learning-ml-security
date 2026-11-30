# Robust aggregation: evidence review

All 18 stored terminal results reconcile with 180 per-round records and the published means and sample standard deviations. The audit also validates 300 fuzzy diagnostic rows. Historical files are unchanged.

| Defence | Mean paired ASR reduction (percentage points) | Range across three seeds |
|---|---:|---:|
| backdoor_trimmed_mean | 6.341 | 3.925 to 9.180 |
| fuzzy_reliability_backdoor | 7.018 | 3.914 to 10.621 |
| label_poisoning_median | 0.117 | 0.000 to 0.176 |

The three malicious clients receive mean total weight 17.69%, compared with 30% under equal weighting. This remains insufficient: mean backdoor ASR exceeds 90% for both tested defences.

The measured reductions describe these specific seeds and configurations. Pairing does not create additional independent evidence; three seeds do not support a broad security claim. Clean accuracy alone hides targeted failure. A no-attack ASR of zero in legacy files is a placeholder, not an evaluated attack rate.

Decision: retain these methods as research baselines, not deployed protection. New server validation rejects malformed inputs but does not identify finite, well-formed malicious updates. Stronger threat models and fresh experiments are required before any robustness claim.

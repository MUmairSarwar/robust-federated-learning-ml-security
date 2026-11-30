# Validation and benchmark evidence

## Scope

The implementation validates client updates and experiment inputs, exposes metric denominators, and independently reconciles the existing benchmark tables. It does not add a new defence, strengthen the simulated attacks or claim new training results for the full benchmark. The original 18 runs and their negative findings remain unchanged.

## Server contract

Every client must return the same nonempty parameter keys and tensor shapes. Tensors must be floating point, finite and representable in float32. Corresponding parameter devices must agree. FedAvg requires one finite positive integer sample count per client. Trimming ratios must lie in [0, 0.5), and an unknown aggregation method fails before aggregation.

Fuzzy vectors use sorted parameter keys so that dictionary insertion order cannot change alignment. Its weights and intermediate magnitudes must remain finite. These checks reject malformed inputs; a finite, well-formed poisoned update can still pass. No malicious-client detection guarantee follows from input validation.

Experiment configuration rejects invalid training counts, fractions, labels, trigger sizes and learning parameters. The server checks that the number of client loaders matches the configuration. Floating-point normalization and canonical parameter order can cause small numerical changes; historical tables are not silently regenerated.

## Attack metrics

Backdoor ASR uses triggered test samples whose original label is not the target. Source-to-target error uses only samples with the specified source label. Empty eligible sets raise a clear error rather than reporting a misleading zero. The existing float-return API is preserved for ordinary calls; an optional count-return mode exposes (rate, successes, eligible).

New per-round outputs contain attack_successes and attack_eligible. For attack=none, both counts are zero and the legacy attack_success_rate=0 remains a placeholder, not an empirical attack evaluation. Clean evaluation rejects an empty loader.

New runs also write a manifest with complete configuration, package versions, Python version, device, client sample counts, actual malicious-client IDs and measured elapsed time. Timing is serial wall time, not network or distributed-system latency. Simulated labels identifying malicious clients are used only for evaluation and reporting, not as aggregation inputs.

## Reconciliation

The audit verifies:

1. Eighteen unique experiment/seed combinations and the required seeds 42, 43 and 44.
2. Ten ordered rounds per run, finite metrics and valid probability ranges.
3. Terminal metrics against the published per-run table.
4. Published means and sample standard deviations against recomputed values.
5. All 300 fuzzy diagnostic rows, client identities, complementary degrees, zero uncertainty and consistency of reliability scores.
6. Malicious-client weight reconstructed by stable softmax of stored scores.

Comparisons pair each defence with FedAvg under the same attack and seed. The output includes each paired difference, not only an average. Three seeds are too few for broad security or significance claims. This audit checks consistency of stored evidence; it cannot recover missing training provenance or independently validate the original raw predictions.

## Reproduce

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python -m pytest -q
python tools/audit_benchmarks.py
python tools/smoke_aggregators.py --out /tmp/fl-smoke
```

The audit works offline and writes results/audit. The integration suite downloads MNIST if needed, then runs four one-round checks with 300 training samples, 128 test samples, three clients and one malicious client. These checks exercise FedAvg, median, trimmed mean and fuzzy aggregation with explicit attack denominators. They are too small to establish comparative robustness. With three clients and trim_ratio=0.2, the trim count is zero; the separate unit test verifies nonzero trimming.

The full benchmark is deliberately not rerun as part of routine CI. Its existing manual workflow remains available. The test workflow runs the complete unit suite, the offline evidence audit and all four real-MNIST integration checks, and uploads generated audit artifacts. Original benchmark files must remain unchanged.

## Outputs and interpretation

- paired_differences.csv: clean-accuracy changes and ASR reductions in percentage points, paired by seed.
- fuzzy_weight_audit.csv: total malicious-client weight and largest/smallest client weight ratio per round.
- manifest.json: verified record counts, source-file hashes and audit scope.
- evidence.svg: individual backdoor seed outcomes and reconstructed malicious weight trajectories.
- executive_summary.md: measured findings and the decision implications.

The fuzzy rule assigns roughly 17.7% of aggregate weight to the three malicious clients, versus 30% for equal weighting. That reduction does not eliminate the backdoor: the archived trimmed-mean and fuzzy means still exceed 90% ASR. Near-unchanged clean accuracy is therefore insufficient evidence of safety. This study supports careful evaluation of failure modes, not deployment of these heuristics as protection.

"""Reconcile stored benchmark evidence without rerunning or altering training."""
from pathlib import Path
import argparse
import hashlib
import json
import re

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]


def audit(root=ROOT, out=None):
    root = Path(root); out = Path(out or root / 'results/audit'); out.mkdir(parents=True, exist_ok=True)
    source = root / 'results'
    raw = pd.read_csv(source / 'benchmark_runs.csv')
    summary = pd.read_csv(source / 'benchmark_summary.csv')
    if raw.duplicated(['experiment', 'seed']).any() or len(raw) != 18:
        raise ValueError('Expected 18 unique experiment/seed runs')
    metrics = ['clean_accuracy', 'attack_success_rate', 'test_loss']
    if not np.isfinite(raw[metrics].to_numpy()).all():
        raise ValueError('Nonfinite benchmark values')
    inputs = [source / 'benchmark_runs.csv', source / 'benchmark_summary.csv']
    for experiment, group in raw.groupby('experiment'):
        if set(group.seed) != {42, 43, 44}:
            raise ValueError('Unmatched benchmark seeds')
        recorded = summary.loc[summary.experiment == experiment]
        if len(recorded) != 1 or int(recorded.iloc[0].runs) != 3:
            raise ValueError('Invalid benchmark summary group')
        for metric in metrics:
            for statistic in ['mean', 'std']:
                actual = getattr(group[metric], statistic)()
                if not np.isclose(actual, recorded.iloc[0][metric + '_' + statistic], atol=1e-12, rtol=0):
                    raise ValueError(f'Summary mismatch: {experiment}/{metric}/{statistic}')
        for row in group.itertuples():
            path = source / 'benchmarks/tables' / f'{experiment}_seed{row.seed}_metrics.csv'
            history = pd.read_csv(path); inputs.append(path)
            if history['round'].tolist() != list(range(1, 11)):
                raise ValueError('Expected ten ordered rounds')
            if not np.isfinite(history[metrics].to_numpy()).all():
                raise ValueError('Nonfinite history')
            if not history[['clean_accuracy', 'attack_success_rate']].apply(lambda c: c.between(0, 1).all()).all():
                raise ValueError('Rates outside [0, 1]')
            for metric in metrics:
                if not np.isclose(history.iloc[-1][metric], getattr(row, metric), atol=1e-12, rtol=0):
                    raise ValueError('Terminal history does not match benchmark run')
    pairs = []
    for defense, baseline in [('backdoor_trimmed_mean', 'backdoor_fedavg'),
                              ('fuzzy_reliability_backdoor', 'backdoor_fedavg'),
                              ('label_poisoning_median', 'label_poisoning_fedavg')]:
        a = raw.query('experiment == @defense').set_index('seed')
        b = raw.query('experiment == @baseline').set_index('seed')
        for seed in [42, 43, 44]:
            pairs.append({'defense': defense, 'reference': baseline, 'seed': seed,
                'clean_accuracy_delta_pp': 100 * (a.loc[seed, 'clean_accuracy'] - b.loc[seed, 'clean_accuracy']),
                'asr_reduction_pp': 100 * (b.loc[seed, 'attack_success_rate'] - a.loc[seed, 'attack_success_rate'])})
    paired = pd.DataFrame(pairs); paired.to_csv(out / 'paired_differences.csv', index=False)
    weights = []
    for seed in [42, 43, 44]:
        path = source / 'benchmarks/tables' / f'fuzzy_reliability_backdoor_seed{seed}_reliability.csv'
        frame = pd.read_csv(path); inputs.append(path)
        if len(frame) != 100 or frame.duplicated(['round', 'client']).any() or set(frame['round']) != set(range(1, 11)):
            raise ValueError('Incomplete or duplicate reliability diagnostics')
        for round_id, group in frame.groupby('round'):
            if set(group.client) != set(range(10)) or not group.malicious.isin([True, False]).all():
                raise ValueError('Invalid client identities')
            if set(group.loc[group.malicious, 'client']) != {0, 1, 2}:
                raise ValueError('Unexpected malicious-client labels')
            vals = group[['membership', 'nonmembership', 'uncertainty', 'reliability_score']]
            if not np.isfinite(vals.to_numpy()).all():
                raise ValueError('Nonfinite fuzzy diagnostics')
            if not np.allclose(group.membership + group.nonmembership, 1, atol=1e-6):
                raise ValueError('Noncomplementary archived degrees')
            if not np.allclose(group.reliability_score, group.membership - group.nonmembership, atol=1e-6):
                raise ValueError('Inconsistent archived score')
            if group.uncertainty.abs().max() > 1e-6:
                raise ValueError('Unexpected archived uncertainty')
            logits = group.reliability_score.to_numpy(); w = np.exp(logits - logits.max()); w /= w.sum()
            weights.append({'seed': seed, 'round': round_id, 'malicious_weight': float(w[group.malicious.to_numpy()].sum()),
                            'largest_smallest_ratio': float(w.max() / w.min())})
    weights = pd.DataFrame(weights); weights.to_csv(out / 'fuzzy_weight_audit.csv', index=False)
    result = {'audited_runs': len(raw), 'audited_rounds': len(raw) * 10, 'audited_reliability_rows': 300,
              'mean_malicious_weight': float(weights.malicious_weight.mean()),
              'largest_weight_ratio': float(weights.largest_smallest_ratio.max()),
              'theoretical_weight_ratio_bound': float(np.exp(2)),
              'source_sha256': {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},
              'scope': 'Stored evidence reconciliation; not a fresh 18-run training benchmark',
              'statistics': 'Paired by seed; only three seeds, no significance or generalization claim'}
    (out / 'manifest.json').write_text(json.dumps(result, indent=2) + '\n')
    plt.rcParams['svg.hashsalt'] = 'fl-evidence-audit'
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    names = ['backdoor_fedavg', 'backdoor_trimmed_mean', 'fuzzy_reliability_backdoor']
    for i, name in enumerate(names):
        values = raw.query('experiment == @name').attack_success_rate * 100
        axes[0].scatter([i] * len(values), values, s=45)
        axes[0].plot([i-.2, i+.2], [values.mean()] * 2, color='black')
    axes[0].set(xticks=range(3), xticklabels=['FedAvg', 'Trimmed mean', 'Fuzzy'], ylim=(0, 105),
                ylabel='Backdoor attack success (%)', title='Each point is one archived seed')
    for seed, group in weights.groupby('seed'):
        axes[1].plot(group['round'], group.malicious_weight * 100, 'o-', label=f'Seed {seed}')
    axes[1].axhline(30, linestyle='--', color='grey', label='Equal weighting')
    axes[1].set(xlabel='Round', ylabel='Weight assigned to malicious clients (%)', title='Down-weighting does not remove the backdoor')
    axes[1].legend(fontsize=8)
    fig.savefig(out / 'evidence.svg', metadata={'Date': None}); fig.savefig(out / 'evidence.png', dpi=140); plt.close(fig)
    p = out / 'evidence.svg'; p.write_text('\n'.join(s.rstrip() for s in p.read_text().splitlines()) + '\n')
    lines = ['# Robust aggregation: evidence review', '',
        'All 18 stored terminal results reconcile with 180 per-round records and the published means and sample standard deviations. The audit also validates 300 fuzzy diagnostic rows. Historical files are unchanged.', '',
        '| Defence | Mean paired ASR reduction (percentage points) | Range across three seeds |',
        '|---|---:|---:|']
    for name, group in paired.groupby('defense'):
        lines.append(f'| {name} | {group.asr_reduction_pp.mean():.3f} | {group.asr_reduction_pp.min():.3f} to {group.asr_reduction_pp.max():.3f} |')
    lines += ['', f'The three malicious clients receive mean total weight {result["mean_malicious_weight"]:.2%}, compared with 30% under equal weighting. This remains insufficient: mean backdoor ASR exceeds 90% for both tested defences.', '',
        'The measured reductions describe these specific seeds and configurations. Pairing does not create additional independent evidence; three seeds do not support a broad security claim. Clean accuracy alone hides targeted failure. A no-attack ASR of zero in legacy files is a placeholder, not an evaluated attack rate.', '',
        'Decision: retain these methods as research baselines, not deployed protection. New server validation rejects malformed inputs but does not identify finite, well-formed malicious updates. Stronger threat models and fresh experiments are required before any robustness claim.']
    (out / 'executive_summary.md').write_text('\n'.join(lines) + '\n')
    print(json.dumps({k:v for k,v in result.items() if k != 'source_sha256'}, indent=2))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args(); audit(out=args.out)

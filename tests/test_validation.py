import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset
from config import Config
from defenses.robust_aggregation import aggregate
from defenses.fuzzy_reliability import fuzzy_scores
from evaluation.metrics import evaluate, backdoor_asr, source_to_target_rate


@pytest.mark.parametrize('updates', [[], [{}], [{'x': torch.tensor([float('nan')])}],
    [{'x': torch.tensor([1.])}, {'y': torch.tensor([2.])}],
    [{'x': torch.tensor([1.])}, {'x': torch.tensor([2., 3.])}],
    [{'x': torch.tensor([1])}], [{'x': torch.tensor([])}]])
def test_bad_updates_rejected(updates):
    with pytest.raises(ValueError): aggregate(updates)


@pytest.mark.parametrize('counts', [[0, 0], [-1, 2], [1], [np.inf, 1], [1.5, 2]])
def test_bad_sample_counts_rejected(counts):
    with pytest.raises(ValueError): aggregate([{'x': torch.tensor([1.])}] * 2, sample_counts=counts)


def test_weighted_mean_accepts_array_counts_without_mutation():
    counts = np.array([1, 3]); updates = [{'x': torch.tensor([2.])}, {'x': torch.tensor([6.])}]
    result, _ = aggregate(updates, sample_counts=counts)
    assert result['x'].item() == 5
    assert counts.tolist() == [1, 3] and updates[0]['x'].item() == 2


def test_fuzzy_key_order_invariant():
    a = [{'x': torch.tensor([1., 2.]), 'y': torch.tensor([3.])},
         {'x': torch.tensor([2., 4.]), 'y': torch.tensor([6.])}]
    b = [a[0], {'y': a[1]['y'], 'x': a[1]['x']}]
    wa, _ = fuzzy_scores(a); wb, detail = fuzzy_scores(b)
    torch.testing.assert_close(wa, wb)
    assert detail['uncertainty'].max() < 1e-6
    assert wb.max() / wb.min() <= np.exp(2) + 1e-6


def test_even_median_and_trimmed_mean_match_reference():
    values = torch.tensor([1., 2., 4., 100.])
    updates = [{'x': v.reshape(1)} for v in values]
    assert aggregate(updates, 'median')[0]['x'].item() == 2
    assert aggregate(updates, 'trimmed_mean', trim_ratio=.25)[0]['x'].item() == 3
    with pytest.raises(ValueError): aggregate(updates, trim_ratio=-.1)


@pytest.mark.parametrize('kw', [{'poison_fraction': -1}, {'malicious_client_fraction': np.nan},
    {'local_epochs': 0}, {'learning_rate': np.inf}, {'num_clients': 1.5}, {'trigger_size': 0},
    {'trigger_size': 29}, {'max_train_samples': 1}, {'source_label': 11}, {'batch_size': True}])
def test_config_rejects_invalid_values(kw):
    with pytest.raises(ValueError): Config(**kw).validate()


class ConstantTarget(torch.nn.Module):
    def forward(self, x):
        logits = torch.zeros(len(x), 10); logits[:, 0] = 1
        return logits


def test_asr_denominator_excludes_target_class():
    loader = DataLoader(TensorDataset(torch.zeros(3, 1, 28, 28), torch.tensor([0, 1, 2])))
    assert backdoor_asr(ConstantTarget(), loader, 'cpu', return_counts=True) == (1., 2, 2)


def test_empty_attack_denominators_fail_explicitly():
    loader = DataLoader(TensorDataset(torch.zeros(3, 1, 28, 28), torch.zeros(3, dtype=torch.long)))
    with pytest.raises(ValueError): backdoor_asr(ConstantTarget(), loader, 'cpu')
    with pytest.raises(ValueError): source_to_target_rate(ConstantTarget(), loader, 'cpu')
    empty = DataLoader(TensorDataset(torch.zeros(0, 1, 28, 28), torch.zeros(0, dtype=torch.long)))
    with pytest.raises(ValueError): evaluate(ConstantTarget(), empty, 'cpu')

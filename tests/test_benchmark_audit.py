from pathlib import Path
import shutil
import sys
import pandas as pd
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.audit_benchmarks import audit


@pytest.mark.parametrize('case', ['terminal', 'duplicate_seed', 'diagnostic'])
def test_corrupted_benchmark_evidence_is_rejected(tmp_path, case):
    root = Path(__file__).resolve().parents[1]
    shutil.copytree(root / 'results/benchmarks', tmp_path / 'results/benchmarks')
    for name in ['benchmark_runs.csv', 'benchmark_summary.csv']:
        shutil.copy(root / 'results' / name, tmp_path / 'results' / name)
    if case == 'terminal':
        path = tmp_path / 'results/benchmarks/tables/backdoor_fedavg_seed42_metrics.csv'
        data = pd.read_csv(path); data.loc[9, 'clean_accuracy'] = .5
    elif case == 'duplicate_seed':
        path = tmp_path / 'results/benchmark_runs.csv'
        data = pd.read_csv(path); data.loc[1, 'seed'] = data.loc[0, 'seed']
    else:
        path = tmp_path / 'results/benchmarks/tables/fuzzy_reliability_backdoor_seed42_reliability.csv'
        data = pd.read_csv(path); data.loc[0, 'uncertainty'] = .5
    data.to_csv(path, index=False)
    with pytest.raises(ValueError): audit(tmp_path, tmp_path / 'audit')

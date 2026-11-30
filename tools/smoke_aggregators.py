"""One-round MNIST integration checks; outputs are not benchmark conclusions."""
from pathlib import Path
import argparse
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import torch
from config import Config
from data.mnist import load_mnist, partition_clients
from federated.server import run_federated
from model import MNISTCNN
from utils.seed import set_seed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', default='/tmp/fl-smoke')
    args = parser.parse_args()
    torch.set_num_threads(2)
    for method in ['fedavg', 'median', 'trimmed_mean', 'fuzzy']:
        cfg = Config(experiment_name='smoke_' + method, output_dir=args.out, num_clients=3,
            rounds=1, batch_size=32, max_train_samples=300, max_test_samples=128,
            aggregation=method, attack='backdoor', malicious_client_fraction=1/3)
        cfg.validate(); set_seed(cfg.seed)
        train, _, loader = load_mnist(cfg.data_dir, cfg.batch_size, cfg.test_batch_size,
                                     cfg.max_train_samples, cfg.max_test_samples)
        clients = partition_clients(train, cfg.num_clients, cfg.batch_size, cfg.seed)
        result = run_federated(MNISTCNN(), clients, loader, cfg, torch.device('cpu'))
        row = result.iloc[0]
        assert row.attack_eligible > 0
        assert row.attack_successes / row.attack_eligible == row.attack_success_rate
        assert 0 <= row.clean_accuracy <= 1
    print('All four aggregation paths completed with one malicious client and explicit ASR denominators.')


if __name__ == '__main__':
    main()

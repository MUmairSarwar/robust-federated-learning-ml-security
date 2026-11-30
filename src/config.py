"""Configuration loading and validation."""
from dataclasses import asdict, dataclass
from pathlib import Path
import yaml
import math


@dataclass
class Config:
    experiment_name: str = "baseline_fedavg"
    seed: int = 42
    data_dir: str = "data"
    output_dir: str = "results"
    num_clients: int = 10
    rounds: int = 10
    local_epochs: int = 1
    batch_size: int = 64
    test_batch_size: int = 256
    learning_rate: float = 0.01
    momentum: float = 0.9
    aggregation: str = "fedavg"
    weighted_fedavg: bool = True
    trim_ratio: float = 0.2
    attack: str = "none"
    malicious_client_fraction: float = 0.0
    poison_fraction: float = 0.5
    source_label: int = 1
    target_label: int = 7
    backdoor_target: int = 0
    trigger_size: int = 3
    iid: bool = True
    max_train_samples: int | None = None
    max_test_samples: int | None = None

    def validate(self):
        if self.aggregation not in {"fedavg", "median", "trimmed_mean", "fuzzy"}:
            raise ValueError(f"Unknown aggregation: {self.aggregation}")
        if self.attack not in {"none", "label_poisoning", "backdoor"}:
            raise ValueError(f"Unknown attack: {self.attack}")
        if not 0 <= self.trim_ratio < 0.5:
            raise ValueError("trim_ratio must be in [0, 0.5).")
        for name in ("num_clients", "rounds", "local_epochs", "batch_size", "test_batch_size", "trigger_size"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("malicious_client_fraction", "poison_fraction"):
            value = getattr(self, name)
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"{name} must be finite and in [0, 1]")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive")
        if not math.isfinite(self.momentum) or not 0 <= self.momentum < 1:
            raise ValueError("momentum must be finite and in [0, 1)")
        for name in ("source_label", "target_label", "backdoor_target"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= 9:
                raise ValueError(f"{name} must be an MNIST integer label")
        if self.attack == "label_poisoning" and self.source_label == self.target_label:
            raise ValueError("Source and target labels must differ")
        if self.trigger_size > 28:
            raise ValueError("Trigger exceeds MNIST image size")
        for name in ("max_train_samples", "max_test_samples"):
            value = getattr(self, name)
            if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 1):
                raise ValueError(f"{name} must be a positive integer or None")
        if self.max_train_samples is not None and self.max_train_samples < self.num_clients:
            raise ValueError("At least one training sample per client required")


def load_config(path: str) -> Config:
    with open(path, encoding="utf-8") as handle:
        values = yaml.safe_load(handle) or {}
    unknown = set(values) - set(asdict(Config()))
    if unknown:
        raise ValueError(f"Unknown configuration keys: {sorted(unknown)}")
    cfg = Config(**values)
    cfg.validate()
    return cfg


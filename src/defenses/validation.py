"""Validate the tensor contract at the simulated server boundary."""
import torch


def validate_updates(updates):
    if not isinstance(updates, (list, tuple)) or not updates or not updates[0]:
        raise ValueError('A nonempty sequence of nonempty update mappings is required')
    keys = set(updates[0])
    for update in updates:
        if set(update) != keys:
            raise ValueError('All updates must have identical parameter keys')
        for key in keys:
            value = update[key]
            if not isinstance(value, torch.Tensor) or not value.is_floating_point() or not value.numel():
                raise ValueError('Parameters must be nonempty floating-point tensors')
            if value.shape != updates[0][key].shape or value.device != updates[0][key].device:
                raise ValueError('Parameter shapes and devices must match across clients')
            if not torch.isfinite(value).all() or not torch.isfinite(value.float()).all():
                raise ValueError('Updates must be finite and representable in float32')

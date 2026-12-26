"""Parameter counting and automatic ±5% parity matching across architectures."""

from __future__ import annotations

from typing import Callable, Dict, Tuple

import torch.nn as nn

from src.geometry.lattices import FCCLattice
from src.models.cubic_cnn3d import CubicCNN3D
from src.models.graph_18 import Graph18Net
from src.models.octet_conv import OctetConvNet


def count_trainable_params(model: nn.Module) -> int:
    """Return total number of trainable scalar parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def find_best_hidden_dim(
    builder: Callable[[int], nn.Module],
    target_params: int,
    min_dim: int = 4,
    max_dim: int = 96,
) -> Tuple[int, int]:
    """Find hidden_dim whose parameter count is closest to target_params."""
    best_dim = min_dim
    best_params = count_trainable_params(builder(min_dim))
    best_err = abs(best_params - target_params)
    for dim in range(min_dim + 1, max_dim + 1):
        p = count_trainable_params(builder(dim))
        err = abs(p - target_params)
        if err < best_err:
            best_dim, best_params, best_err = dim, p, err
    return best_dim, best_params


def build_matched_configs(
    fcc: FCCLattice, target_params: int = 12000, n_layers: int = 3, tol: float = 0.05
) -> Dict[str, Dict[str, int]]:
    """Return matched hidden_dim and parameter counts (within ±5%) for A and B."""
    octet_a_dim, octet_a_p = find_best_hidden_dim(
        lambda d: OctetConvNet(fcc, hidden_dim=d, n_layers=n_layers, use_bond_mask=False),
        target_params=target_params,
    )
    cubic_a_dim, cubic_a_p = find_best_hidden_dim(
        lambda d: CubicCNN3D(hidden_dim=d, n_layers=n_layers),
        target_params=octet_a_p,
    )

    octet_b_dim, octet_b_p = find_best_hidden_dim(
        lambda d: OctetConvNet(fcc, hidden_dim=d, n_layers=n_layers, use_bond_mask=True),
        target_params=target_params,
    )
    graph_b_dim, graph_b_p = find_best_hidden_dim(
        lambda d: Graph18Net(fcc, hidden_dim=d, n_layers=n_layers),
        target_params=octet_b_p,
    )

    rel_a = abs(cubic_a_p - octet_a_p) / max(octet_a_p, 1)
    rel_b = abs(graph_b_p - octet_b_p) / max(octet_b_p, 1)
    if rel_a > tol:
        raise ValueError(
            f"Benchmark A parity exceeded {tol*100:.1f}%: octet={octet_a_p}, cubic={cubic_a_p} ({rel_a*100:.2f}%)"
        )
    if rel_b > tol:
        raise ValueError(
            f"Benchmark B parity exceeded {tol*100:.1f}%: octet={octet_b_p}, graph18={graph_b_p} ({rel_b*100:.2f}%)"
        )

    return {
        "bench_a_octet": {"hidden_dim": octet_a_dim, "n_layers": n_layers, "params": octet_a_p},
        "bench_a_cubic": {"hidden_dim": cubic_a_dim, "n_layers": n_layers, "params": cubic_a_p},
        "bench_b_octet": {"hidden_dim": octet_b_dim, "n_layers": n_layers, "params": octet_b_p},
        "bench_b_graph18": {"hidden_dim": graph_b_dim, "n_layers": n_layers, "params": graph_b_p},
    }

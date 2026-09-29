from __future__ import annotations
import json
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import torch
from pair3d.data.ppiref_loader import load_ppi
from pair3d.data.graph_builder import EDGE_TYPE_CROSS, build_graph_views
from pair3d.model.tensorize import GraphTensorBatch, graph_to_tensors

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SPLIT_PATH = PROJECT_ROOT / "PPIRef/ppiref/data/splits/ppiref_6A_filtered_clustered_04.json"
MIN_PHYSICAL_CROSS_PAIRS = 20

@dataclass
class PPIBundle:
    ppi_id: str

    views: object

    batch_a: GraphTensorBatch
    batch_b: GraphTensorBatch
    batch_i: GraphTensorBatch

    len_a: int
    len_b: int

    num_cross_pairs: int


def count_physical_cross_pairs(
    graph,
) -> int:
    """
    directed cross edge가 아닌 physical pair 수를 계산한다.
    """

    edge_type = np.asarray(
        graph.edge_type
    )

    edge_pair_id = np.asarray(
        graph.edge_pair_id
    )

    cross_pair_ids = np.unique(
        edge_pair_id[
            edge_type == EDGE_TYPE_CROSS
        ]
    )

    return int(
        len(cross_pair_ids)
    )


def read_official_ppi_ids():
    """
    ppiref_6A_filtered_clustered_04.json의 folds['whole']을 읽는다.
    """

    if not SPLIT_PATH.exists():
        raise FileNotFoundError(
            f"PPIRef split file not found:\n{SPLIT_PATH}"
        )

    with SPLIT_PATH.open(
        "r",
        encoding="utf-8",
    ) as handle:
        data = json.load(
            handle
        )

    if "folds" not in data:
        raise KeyError(
            "Split JSON does not contain 'folds'."
        )

    if "whole" not in data["folds"]:
        raise KeyError(
            "Split JSON does not contain folds['whole']."
        )

    ppi_ids = list(
        data["folds"]["whole"]
    )

    return ppi_ids


def build_ppi_bundle(
    ppi_id: str,
    device: torch.device,
):
    """
    하나의 PPI를 graph + tensor bundle로 변환한다.

    실패하면 caller에서 catch할 수 있게 exception을 그대로 전달한다.
    """

    ppi = load_ppi(
        ppi_id
    )

    views = build_graph_views(
        ppi
    )

    len_a = (
        views.chain_a.num_nodes
    )

    len_b = (
        views.chain_b.num_nodes
    )

    num_cross_pairs = (
        count_physical_cross_pairs(
            views.interface
        )
    )

    if num_cross_pairs < MIN_PHYSICAL_CROSS_PAIRS:
        raise ValueError(
            f"too few physical cross pairs: "
            f"{num_cross_pairs}"
        )

    batch_a = (
        graph_to_tensors(
            views.chain_a
        )
        .to(
            device
        )
    )

    batch_b = (
        graph_to_tensors(
            views.chain_b
        )
        .to(
            device
        )
    )

    batch_i = (
        graph_to_tensors(
            views.interface
        )
        .to(
            device
        )
    )

    return PPIBundle(
        ppi_id=ppi_id,
        views=views,
        batch_a=batch_a,
        batch_b=batch_b,
        batch_i=batch_i,
        len_a=len_a,
        len_b=len_b,
        num_cross_pairs=num_cross_pairs,
    )


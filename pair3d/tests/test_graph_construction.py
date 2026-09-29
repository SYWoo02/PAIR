import torch
from pair3d.data.dataset import build_ppi_bundle
from pair3d.data.graph_builder import INTRA_RADIUS, CROSS_RADIUS


def test_one_ppi_graph():
    bundle = build_ppi_bundle('3hch_A_B', torch.device('cpu'))
    assert (INTRA_RADIUS, CROSS_RADIUS) == (8.0, 10.0)
    assert bundle.batch_i.amino_acid_index.shape[0] == bundle.len_a + bundle.len_b
    assert bundle.num_cross_pairs > 0

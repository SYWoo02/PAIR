import torch
from pair3d.data.dataset import build_ppi_bundle
from pair3d.training import sampler


def test_endpoint_matched_non_edges():
    bundle = build_ppi_bundle('3hch_A_B', torch.device('cpu'))
    structure = sampler.build_structural_cache([bundle])[bundle.ppi_id]
    example = sampler.make_shortcut_audit_example(bundle=bundle, structure=structure, mask_seed=1, negative_seed=2)
    assert len(example.negative_pairs) == example.retained_num_positive > 0
    positive_a = set(example.positive_nodes_a)
    positive_b = set(example.positive_nodes_b)
    for a, b in example.negative_pairs:
        assert a in positive_a and b in positive_b
        assert (a, b) not in structure.true_pairs
        assert structure.distances[a, b - bundle.len_a] > 10.0

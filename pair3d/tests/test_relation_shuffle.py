import torch
from pair3d.data.dataset import build_ppi_bundle
from pair3d.objective.cross_edge_denoising import delete_physical_cross_edges
from pair3d.objective.cross_relation_shuffle import shuffle_cross_relation_geometry


def test_shuffle_preserves_topology():
    bundle = build_ppi_bundle('3hch_A_B', torch.device('cpu'))
    deletion = delete_physical_cross_edges(bundle=bundle, mask_ratio=0.15, seed=1)
    batch = deletion.corrupted_batch
    shuffled, pairs, permutation = shuffle_cross_relation_geometry(corrupted_batch=batch, len_a=bundle.len_a, seed=3)
    assert torch.equal(shuffled.edge_index, batch.edge_index)
    assert torch.equal(shuffled.edge_type, batch.edge_type)
    assert len(pairs) == len(permutation) > 1
    assert all(i != donor for i, donor in enumerate(permutation))

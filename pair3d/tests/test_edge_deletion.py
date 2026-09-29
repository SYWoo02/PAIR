import torch
from pair3d.data.dataset import build_ppi_bundle
from pair3d.objective.cross_edge_denoising import delete_physical_cross_edges


def test_masked_pair_removes_both_directions():
    bundle = build_ppi_bundle('3hch_A_B', torch.device('cpu'))
    deletion = delete_physical_cross_edges(bundle=bundle, mask_ratio=0.15, seed=1)
    assert deletion.selected_pair_ids.numel() > 0
    assert bundle.batch_i.edge_index.shape[1] - deletion.corrupted_batch.edge_index.shape[1] == 2 * deletion.selected_pair_ids.numel()

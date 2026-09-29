"""Small end-to-end check of the migrated Test13 runtime path."""
import torch

from pair3d.data.dataset import build_ppi_bundle
from pair3d.data.graph_builder import CROSS_RADIUS, INTRA_RADIUS
from pair3d.objective.cross_relation_shuffle import shuffle_cross_relation_geometry
from pair3d.training import model_helpers, sampler, trainer


def test_one_ppi_training_and_control():
    device = torch.device('cpu')
    bundle = build_ppi_bundle('3hch_A_B', device)
    assert (INTRA_RADIUS, CROSS_RADIUS) == (8.0, 10.0)
    assert bundle.batch_i.amino_acid_index.shape[0] == bundle.len_a + bundle.len_b
    structure = sampler.build_structural_cache([bundle])[bundle.ppi_id]
    example = sampler.make_shortcut_audit_example(
        bundle=bundle, structure=structure, mask_seed=1, negative_seed=2,
    )
    assert example.retained_num_positive == len(example.negative_pairs) > 0
    clean = bundle.batch_i
    masked = example.deletion.corrupted_batch
    assert clean.edge_index.shape[1] - masked.edge_index.shape[1] == 2 * len(example.deletion.selected_pair_ids)
    true_pairs = structure.true_pairs
    for a, b in example.negative_pairs:
        assert (a, b) not in true_pairs
        assert structure.distances[a, b - bundle.len_a] > 10.0
    shuffled, pairs, permutation = shuffle_cross_relation_geometry(
        corrupted_batch=masked, len_a=bundle.len_a, seed=3,
    )
    assert torch.equal(shuffled.edge_index, masked.edge_index)
    assert torch.equal(shuffled.edge_type, masked.edge_type)
    assert len(pairs) == len(permutation)
    model = model_helpers.make_model(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    optimizer.zero_grad()
    for _ in range(2):
        result = trainer.forward_real_edge_only(model=model, bundle=bundle, example=example)
        assert result['logits'].shape == result['labels'].shape
        (result['loss'] / 2).backward()
    assert model_helpers.gradients_finite(model)
    optimizer.step()
    shuffled_result = trainer.forward_shuffled_edge_only(
        model=model, bundle=bundle, example=example, shuffle_seed=3,
    )
    assert shuffled_result['logits'].shape == result['logits'].shape
    trainer.STRUCTURAL_CACHE = {bundle.ppi_id: structure}
    trainer.CURRENT_EVAL_MASK_SEEDS = {bundle.ppi_id: 1}
    trainer.CURRENT_EVAL_NEG_SEEDS = {bundle.ppi_id: 2}
    metrics = trainer.evaluate_dataset(
        model=model, cpu_bundles=[bundle], fixed_examples={bundle.ppi_id: example},
        device=device, shuffle_seed_base=3, evaluate_shuffle=True,
    )
    assert len(metrics['per_ppi']) == 1
    assert 0 <= metrics['macro_real_auprc'] <= 1
    assert 0 <= metrics['macro_shuffle_auprc'] <= 1

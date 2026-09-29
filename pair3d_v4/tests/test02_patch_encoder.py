"""
PAIR-3D v4
V4-Test2: Patch Representation Forward / Gradient Sanity
===============================================================================

No representation-learning objective yet.

Checks
-------------------------------------------------------------------------------

V4-2A
    Patch output shape is correct.

V4-2B
    Attention weights sum to 1 independently within each patch.

V4-2C
    Patch pooling is invariant to relation-token permutation.

V4-2D
    Different patches do not trivially produce exactly identical embeddings.

V4-2E
    Gradient reaches PatchAttentionPooling.

V4-2F
    Gradient reaches CanonicalRelationEncoder.

V4-2G
    Gradient reaches SharedGeometricEncoder.

V4-2H
    All outputs / gradients remain finite.
"""

from __future__ import annotations

import random

import numpy as np
import torch
import torch.nn.functional as F

from pair3d_v3.model.encoder import (
    SharedGeometricEncoder,
)

from pair3d_v3.model.canonical_relation import (
    CanonicalRelationEncoder,
)

from pair3d_v4.patch.interaction_patch import (
    construct_interaction_patches,
)

from pair3d_v4.model.patch_encoder import (
    InteractionPatchEncoder,
)


# =============================================================================
# Configuration
# =============================================================================

SEED = 42

JACCARD_THRESHOLD = 0.30

HOPS = 1

MIN_PAIRS = 2

PERMUTATION_TOLERANCE = 2e-6

ATTENTION_SUM_TOLERANCE = 1e-6


# =============================================================================
# Dataset
# =============================================================================

def load_small_dataset(
    device,
):

    try:

        from pair3d_v3.legacy_tests.test12.train_small_multi_ppi import (
            select_small_dataset,
        )

    except ModuleNotFoundError:

        from pair3d_v3.test12.train_small_multi_ppi import (
            select_small_dataset,
        )

    return select_small_dataset(
        device=device
    )


# =============================================================================
# Reproducibility
# =============================================================================

def set_seed(
    seed,
):

    random.seed(
        seed
    )

    np.random.seed(
        seed
    )

    torch.manual_seed(
        seed
    )

    if torch.cuda.is_available():

        torch.cuda.manual_seed_all(
            seed
        )


# =============================================================================
# Gradient helpers
# =============================================================================

def gradient_statistics(
    module,
):

    total_norm = 0.0

    max_abs = 0.0

    num_with_grad = 0

    finite = True

    for parameter in module.parameters():

        if parameter.grad is None:

            continue

        num_with_grad += 1

        if not torch.isfinite(
            parameter.grad
        ).all():

            finite = False

        grad = (
            parameter.grad
            .detach()
        )

        total_norm += float(
            grad.norm().item()
        )

        max_abs = max(
            max_abs,
            float(
                grad
                .abs()
                .max()
                .item()
            ),
        )

    return {
        "total_norm":
            total_norm,

        "max_abs":
            max_abs,

        "num_with_grad":
            num_with_grad,

        "finite":
            finite,
    }


# =============================================================================
# Main
# =============================================================================

def main():

    set_seed(
        SEED
    )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else
        "cpu"
    )

    print(
        "=" * 100
    )

    print(
        "PAIR-3D v4 — V4-Test2: "
        "Patch Representation Forward / Gradient Sanity"
    )

    print(
        "=" * 100
    )

    print(
        f"\nDevice: {device}"
    )

    (
        train_bundles,
        val_bundles,
        skipped,
    ) = load_small_dataset(
        device=device
    )

    print(
        f"Train PPIs : {len(train_bundles)}"
    )

    print(
        f"Val PPIs   : {len(val_bundles)}"
    )

    print(
        f"Skipped    : {len(skipped)}"
    )

    # -------------------------------------------------------------------------
    # Use one deterministic PPI for detailed computational sanity.
    # -------------------------------------------------------------------------

    bundle = (
        train_bundles[
            0
        ]
    )

    print(
        f"\nTest PPI: {bundle.ppi_id}"
    )

    patch_result = (
        construct_interaction_patches(
            bundle=(
                bundle
            ),

            hops=(
                HOPS
            ),

            min_pairs=(
                MIN_PAIRS
            ),

            jaccard_threshold=(
                JACCARD_THRESHOLD
            ),
        )
    )

    patches = (
        patch_result[
            "selected"
        ]
    )

    print(
        f"Selected patches: "
        f"{len(patches)}"
    )

    print(
        "Patch sizes: "
        +
        str(
            [
                len(
                    patch.pair_ids
                )
                for patch
                in patches
            ]
        )
    )

    if len(
        patches
    ) < 2:

        raise RuntimeError(
            "Need at least two patches "
            "for V4-Test2."
        )

    # =========================================================================
    # Models
    # =========================================================================

    geometric_encoder = (
        SharedGeometricEncoder()
        .to(
            device
        )
    )

    relation_encoder = (
        CanonicalRelationEncoder()
        .to(
            device
        )
    )

    patch_encoder = (
        InteractionPatchEncoder(
            relation_dim=128
        )
        .to(
            device
        )
    )

    geometric_encoder.train()

    relation_encoder.train()

    patch_encoder.train()

    # =========================================================================
    # Forward
    # =========================================================================

    output = (
        patch_encoder(
            bundle=(
                bundle
            ),

            patches=(
                patches
            ),

            geometric_encoder=(
                geometric_encoder
            ),

            relation_encoder=(
                relation_encoder
            ),
        )
    )

    patch_embeddings = (
        output[
            "patch_embeddings"
        ]
    )

    attention_weights = (
        output[
            "attention_weights"
        ]
    )

    relation_tokens = (
        output[
            "relation_tokens"
        ]
    )

    print(
        "\nForward"
    )

    print(
        "-" * 100
    )

    print(
        "Patch embedding shape : "
        f"{tuple(patch_embeddings.shape)}"
    )

    print(
        "Expected shape        : "
        f"({len(patches)}, 128)"
    )

    # =========================================================================
    # A. Shape
    # =========================================================================

    shape_pass = (
        tuple(
            patch_embeddings.shape
        )
        ==
        (
            len(
                patches
            ),
            128,
        )
    )

    # =========================================================================
    # B. Attention normalization
    # =========================================================================

    attention_errors = []

    for weights in attention_weights:

        attention_errors.append(
            abs(
                float(
                    weights
                    .sum()
                    .item()
                )
                -
                1.0
            )
        )

    max_attention_error = max(
        attention_errors
    )

    attention_pass = (
        max_attention_error
        <
        ATTENTION_SUM_TOLERANCE
    )

    print(
        f"Max |sum(attn)-1|      : "
        f"{max_attention_error:.8e}"
    )

    # =========================================================================
    # C. Permutation invariance
    # =========================================================================

    # Take first patch relation-token set.
    tokens = (
        relation_tokens[
            0
        ]
    )

    original_pool = (
        patch_encoder
        .pooler(
            tokens
        )[
            "patch_embedding"
        ]
    )

    permutation = torch.randperm(
        tokens.shape[
            0
        ],
        device=(
            tokens.device
        ),
    )

    shuffled_tokens = (
        tokens[
            permutation
        ]
    )

    shuffled_pool = (
        patch_encoder
        .pooler(
            shuffled_tokens
        )[
            "patch_embedding"
        ]
    )

    permutation_error = float(
        (
            original_pool
            -
            shuffled_pool
        )
        .abs()
        .max()
        .item()
    )

    permutation_pass = (
        permutation_error
        <
        PERMUTATION_TOLERANCE
    )

    print(
        f"Permutation max error  : "
        f"{permutation_error:.8e}"
    )

    # =========================================================================
    # D. Patch diversity
    # =========================================================================

    normalized_embeddings = F.normalize(
        patch_embeddings,
        p=2,
        dim=-1,
    )

    similarity = (
        normalized_embeddings
        @
        normalized_embeddings.transpose(
            0,
            1,
        )
    )

    num_patches = int(
        similarity.shape[
            0
        ]
    )

    identity = torch.eye(
        num_patches,
        dtype=torch.bool,
        device=(
            similarity.device
        ),
    )

    off_diagonal = (
        similarity[
            ~identity
        ]
    )

    mean_patch_cosine = float(
        off_diagonal
        .mean()
        .item()
    )

    max_patch_cosine = float(
        off_diagonal
        .max()
        .item()
    )

    # Exact equality is the computational failure we care about at this stage.
    max_embedding_difference = 0.0

    for i in range(
        num_patches
    ):

        for j in range(
            i + 1,
            num_patches
        ):

            difference = float(
                (
                    patch_embeddings[
                        i
                    ]
                    -
                    patch_embeddings[
                        j
                    ]
                )
                .abs()
                .max()
                .item()
            )

            max_embedding_difference = max(
                max_embedding_difference,
                difference,
            )

    diversity_pass = (
        max_embedding_difference
        >
        1e-6
    )

    print(
        f"Mean patch cosine       : "
        f"{mean_patch_cosine:.6f}"
    )

    print(
        f"Max patch cosine        : "
        f"{max_patch_cosine:.6f}"
    )

    print(
        f"Max embedding difference: "
        f"{max_embedding_difference:.6f}"
    )

    # =========================================================================
    # Output finite
    # =========================================================================

    output_finite_pass = (
        torch.isfinite(
            patch_embeddings
        )
        .all()
        .item()
    )

    # =========================================================================
    # E/F/G. Gradient path
    # =========================================================================

    # -------------------------------------------------------------------------
    # This is NOT a scientific objective.
    #
    # We only need a scalar that depends on all patch representations so that
    # we can verify end-to-end differentiability.
    # -------------------------------------------------------------------------

    pseudo_target = torch.linspace(
        -1.0,
        1.0,
        steps=128,
        dtype=(
            patch_embeddings.dtype
        ),
        device=(
            patch_embeddings.device
        ),
    )

    pseudo_scores = (
        patch_embeddings
        @
        pseudo_target
    )

    pseudo_loss = (
        pseudo_scores
        .square()
        .mean()
    )

    print(
        "\nGradient path"
    )

    print(
        "-" * 100
    )

    print(
        f"Pseudo loss             : "
        f"{float(pseudo_loss.item()):.8f}"
    )

    for module in [
        geometric_encoder,
        relation_encoder,
        patch_encoder,
    ]:

        module.zero_grad(
            set_to_none=True
        )

    pseudo_loss.backward()

    geometric_grad = (
        gradient_statistics(
            geometric_encoder
        )
    )

    relation_grad = (
        gradient_statistics(
            relation_encoder
        )
    )

    patch_grad = (
        gradient_statistics(
            patch_encoder
        )
    )

    print(
        "\nPatch encoder gradient"
    )

    print(
        f"  params with grad : "
        f"{patch_grad['num_with_grad']}"
    )

    print(
        f"  total grad norm  : "
        f"{patch_grad['total_norm']:.8e}"
    )

    print(
        f"  max abs grad     : "
        f"{patch_grad['max_abs']:.8e}"
    )

    print(
        "\nRelation encoder gradient"
    )

    print(
        f"  params with grad : "
        f"{relation_grad['num_with_grad']}"
    )

    print(
        f"  total grad norm  : "
        f"{relation_grad['total_norm']:.8e}"
    )

    print(
        f"  max abs grad     : "
        f"{relation_grad['max_abs']:.8e}"
    )

    print(
        "\nGeometric encoder gradient"
    )

    print(
        f"  params with grad : "
        f"{geometric_grad['num_with_grad']}"
    )

    print(
        f"  total grad norm  : "
        f"{geometric_grad['total_norm']:.8e}"
    )

    print(
        f"  max abs grad     : "
        f"{geometric_grad['max_abs']:.8e}"
    )

    patch_gradient_pass = (
        patch_grad[
            "num_with_grad"
        ]
        >
        0
        and
        patch_grad[
            "total_norm"
        ]
        >
        0.0
    )

    relation_gradient_pass = (
        relation_grad[
            "num_with_grad"
        ]
        >
        0
        and
        relation_grad[
            "total_norm"
        ]
        >
        0.0
    )

    geometric_gradient_pass = (
        geometric_grad[
            "num_with_grad"
        ]
        >
        0
        and
        geometric_grad[
            "total_norm"
        ]
        >
        0.0
    )

    gradient_finite_pass = (
        patch_grad[
            "finite"
        ]
        and
        relation_grad[
            "finite"
        ]
        and
        geometric_grad[
            "finite"
        ]
    )

    # =========================================================================
    # Attention diagnostics
    # =========================================================================

    print(
        "\nAttention diagnostics"
    )

    print(
        "-" * 100
    )

    for patch_index in range(
        min(
            5,
            len(
                patches
            ),
        )
    ):

        weights = (
            attention_weights[
                patch_index
            ]
        )

        print(
            f"Patch {patch_index:2d} | "
            f"relations="
            f"{len(patches[patch_index].pair_ids):2d} | "
            f"attn min="
            f"{float(weights.min().item()):.5f} | "
            f"mean="
            f"{float(weights.mean().item()):.5f} | "
            f"max="
            f"{float(weights.max().item()):.5f}"
        )

    # =========================================================================
    # Final checks
    # =========================================================================

    print(
        "\n"
        +
        "=" * 100
    )

    print(
        "V4-Test2 Checks"
    )

    print(
        "=" * 100
    )

    checks = [
        (
            "V4-2A Patch embedding shape",
            shape_pass,
        ),

        (
            "V4-2B Attention normalization",
            attention_pass,
        ),

        (
            "V4-2C Relation permutation invariance",
            permutation_pass,
        ),

        (
            "V4-2D Non-identical patch outputs",
            diversity_pass,
        ),

        (
            "V4-2E Patch pooling gradient",
            patch_gradient_pass,
        ),

        (
            "V4-2F Relation encoder gradient",
            relation_gradient_pass,
        ),

        (
            "V4-2G Geometric encoder gradient",
            geometric_gradient_pass,
        ),

        (
            "V4-2H Finite outputs / gradients",
            (
                output_finite_pass
                and
                gradient_finite_pass
            ),
        ),
    ]

    for name, passed in checks:

        print(
            f"[{name}] "
            +
            (
                "PASS"
                if passed
                else
                "FAIL"
            )
        )

    overall_pass = all(
        passed
        for _, passed
        in checks
    )

    print(
        "\n"
        +
        (
            "V4-Test2 OVERALL: PASS"
            if overall_pass
            else
            "V4-Test2 OVERALL: FAIL"
        )
    )

    print(
        "\nImportant:"
    )

    print(
        "This test establishes computational validity only."
    )

    print(
        "High/low patch cosine similarity at random initialization "
        "is diagnostic and is NOT yet evidence of representation quality."
    )


if __name__ == "__main__":
    main()
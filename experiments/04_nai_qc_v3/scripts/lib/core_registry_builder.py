from __future__ import annotations

from collections import Counter


class RegistryConstructionError(RuntimeError):
    pass


def require(condition, message):
    if not condition:
        raise RegistryConstructionError(message)


def flag(value):
    return "TRUE" if value else "FALSE"


POSITION_FIELDS = [
    "pdb_id",
    "entity_id",
    "label_asym_id",
    "label_seq_id",
    "sequence_index",
    "position_aligned_aa",
    "projection_source",
    "projection_reason",
    "raw_component_alternatives",
    "component_alternative_count",
    "numbered_atom_site_present",
    "numbered_atom_row_count",
    "policy_version",
    "policy_freeze_sha256",
    "biological_precursor_verified",
    "coordinate_validation_status",
    "graph_node_eligibility_status",
    "training_eligible",
]


CHEMICAL_FIELDS = [
    "pdb_id",
    "entity_id",
    "label_asym_id",
    "label_seq_id",
    "sequence_index",
    "raw_component_id",
    "component_projection_aa",
    "position_aligned_aa",
    "component_projection_source",
    "component_projection_reason",
    "normalization_class",
    "parent_aa_candidate",
    "ccd_component_type",
    "ccd_parent_raw",
    "ccd_parent_tokens",
    "ccd_one_letter_code_raw",
    "identity_status",
    "backbone_status",
    "stereochemistry_status",
    "parent_evidence_source",
    "chemical_subtype",
    "chemical_subtype_status",
    "residue_policy_decision",
    "residue_policy_source",
    "residue_parent_evidence_status",
    "requires_context_review",
    "component_atom_site_present",
    "component_atom_row_count",
    "position_exception_applied",
    "policy_version",
    "policy_freeze_sha256",
    "biological_precursor_verified",
    "atom_bond_topology_verified",
    "backbone_geometry_verified",
    "coordinate_validation_status",
    "training_eligible",
]


def build_core_records(extracted_records, resolver):

    position_rows = []
    chemical_rows = []

    position_keys = set()
    component_keys = set()

    used_residue_policies = set()
    used_position_exceptions = set()

    counts = Counter()
    aa_counts = Counter()
    projection_counts = Counter()
    component_counts = Counter()

    for record in extracted_records:

        pk = (
            record["pdb_id"],
            record["label_asym_id"],
            record["label_seq_id"],
        )

        require(
            pk not in position_keys,
            f"DUPLICATE_POSITION_KEY: {pk}"
        )

        position_keys.add(pk)

        components = record["raw_components"]
        atom_counts = record["component_atom_site_counts"]

        require(
            set(components) == set(atom_counts),
            f"COMPONENT_ATOM_KEY_MISMATCH: {pk}"
        )

        result = resolver.resolve_position(
            *pk,
            components,
            entity_id=record["entity_id"],
        )

        require(
            result["raw_component_alternatives"]
            == sorted(components),
            f"RAW_COMPONENT_LOSS: {pk}"
        )

        require(
            result["component_alternative_count"]
            == len(components),
            f"ALTERNATIVE_COUNT_MISMATCH: {pk}"
        )

        require(
            result["training_eligible"] is False,
            f"UNEXPECTED_TRAINING_APPROVAL: {pk}"
        )

        total_atom_rows = sum(atom_counts.values())

        observed = total_atom_rows > 0

        require(
            observed == record["numbered_atom_site_present"],
            f"POSITION_OBSERVATION_MISMATCH: {pk}"
        )

        common = {
            "pdb_id": pk[0],
            "entity_id": record["entity_id"],
            "label_asym_id": pk[1],
            "label_seq_id": pk[2],
            "sequence_index": record["sequence_index"],
        }

        position_row = {
            **common,

            "position_aligned_aa":
                result["position_aligned_aa"],

            "projection_source":
                result["projection_source"],

            "projection_reason":
                result["projection_reason"],

            "raw_component_alternatives":
                "|".join(sorted(components)),

            "component_alternative_count":
                len(components),

            "numbered_atom_site_present":
                flag(observed),

            "numbered_atom_row_count":
                total_atom_rows,

            "policy_version":
                result["policy_version"],

            "policy_freeze_sha256":
                result["policy_freeze_sha256"],

            "biological_precursor_verified": "FALSE",

            "coordinate_validation_status": "PENDING",

            "graph_node_eligibility_status":
                "PENDING_STRUCTURAL_QC",

            "training_eligible": "FALSE",
        }

        position_rows.append(position_row)

        counts["positions"] += 1
        counts["observed_positions"] += int(observed)
        counts["absent_positions"] += int(not observed)
        counts["numbered_atom_rows"] += total_atom_rows

        aa_counts[result["position_aligned_aa"]] += 1

        projection_counts[
            result["projection_source"]
        ] += 1

        exception_applied = (
            result["position_exception_policy"] is not None
        )

        if exception_applied:
            used_position_exceptions.add(pk)

        if len(components) > 1:
            counts["multi_component_positions"] += 1

        # ----------------------------------
        # Raw chemical representation
        # ----------------------------------

        for item in result["component_records"]:

            comp = item["raw_component_id"]
            rk = pk + (comp,)

            require(
                rk not in component_keys,
                f"DUPLICATE_COMPONENT_KEY: {rk}"
            )

            component_keys.add(rk)

            base = item["component_policy"]

            specific = item["residue_specific_policy"]

            if specific is not None:
                used_residue_policies.add(rk)

            local = specific or {}

            atom_row_count = atom_counts[comp]

            chemical_row = {
                **common,

                "raw_component_id": comp,

                "component_projection_aa":
                    item["component_projection_aa"],

                "position_aligned_aa":
                    result["position_aligned_aa"],

                "component_projection_source":
                    item["component_projection_source"],

                "component_projection_reason":
                    item["projection_reason"],

                "normalization_class":
                    item["normalization_class"],

                "parent_aa_candidate":
                    item["parent_aa_candidate"],

                "ccd_component_type":
                    base["ccd_component_type"],

                "ccd_parent_raw":
                    base["ccd_parent_raw"],

                "ccd_parent_tokens":
                    base["ccd_parent_tokens"],

                "ccd_one_letter_code_raw":
                    base["ccd_one_letter_code_raw"],

                "identity_status":
                    base["identity_status"],

                "backbone_status":
                    base["backbone_status"],

                "stereochemistry_status":
                    base["stereochemistry_status"],

                "parent_evidence_source":
                    base["parent_evidence_source"],

                "chemical_subtype":
                    local.get("chemical_subtype", ""),

                "chemical_subtype_status":
                    local.get(
                        "chemical_subtype_status",
                        "NOT_ASSIGNED"
                    ),

                "residue_policy_decision":
                    local.get(
                        "residue_policy_decision", ""
                    ),

                "residue_policy_source":
                    local.get("policy_source", ""),

                "residue_parent_evidence_status":
                    local.get("parent_evidence_status", ""),

                "requires_context_review":
                    local.get(
                        "requires_context_review",
                        base["requires_context_review"]
                    ),

                "component_atom_site_present":
                    flag(atom_row_count > 0),

                "component_atom_row_count":
                    atom_row_count,

                "position_exception_applied":
                    flag(exception_applied),

                "policy_version":
                    result["policy_version"],

                "policy_freeze_sha256":
                    result["policy_freeze_sha256"],

                "biological_precursor_verified": "FALSE",
                "atom_bond_topology_verified": "FALSE",
                "backbone_geometry_verified": "FALSE",
                "coordinate_validation_status": "PENDING",
                "training_eligible": "FALSE",
            }

            chemical_rows.append(chemical_row)

            counts["components"] += 1

            counts["observed_components"] += int(
                atom_row_count > 0
            )

            counts["absent_components"] += int(
                atom_row_count == 0
            )

            component_counts[comp] += 1

    require(
        len(position_rows) == len(extracted_records),
        "POSITION_ROW_COUNT_MISMATCH"
    )

    require(
        len(chemical_rows) == sum(
            len(r["raw_components"])
            for r in extracted_records
        ),
        "CHEMICAL_ROW_COUNT_MISMATCH"
    )

    require(
        sum(aa_counts.values()) == len(position_rows),
        "SEQUENCE_PROJECTION_COUNT_MISMATCH"
    )

    require(
        sum(
            r["component_atom_row_count"]
            for r in chemical_rows
        ) == counts["numbered_atom_rows"],
        "ATOM_ROW_COUNT_NOT_CONSERVED"
    )

    summary = {
        "counts": dict(counts),
        "position_aa_counts": dict(aa_counts),
        "projection_source_counts": dict(projection_counts),
        "raw_component_counts": dict(component_counts),
        "used_residue_policy_keys":
            sorted(used_residue_policies),
        "used_position_exception_keys":
            sorted(used_position_exceptions),
    }

    return position_rows, chemical_rows, summary

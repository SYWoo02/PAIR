from __future__ import annotations

import csv
import json
import hashlib

from pathlib import Path
from collections import defaultdict


POLICY_VERSION = "V3-01C-3C-3B"

EXPECTED_FREEZE_HASH = (
    "0cf1773e868f62cb4e0a9b396b31e69ece8f4aa2cf76856083a1a5cc4fdeb3fd"
)

ALPHABET = frozenset("ACDEFGHIKLMNPQRSTVWYX")

POLICY_FILES = {
    "component": "01c_03_component_normalization_policy.csv",
    "residue": "01c_03_residue_specific_policy.csv",
    "position": "01c_03_position_exception_policy.csv",
    "representation": "01c_03_representation_policy.json",
}


class PolicyResolutionError(RuntimeError):
    pass


def require(condition, message):
    if not condition:
        raise PolicyResolutionError(message)


def sha256(path):
    h = hashlib.sha256()

    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)

    return h.hexdigest()


def read_json(path):
    with Path(path).open(encoding="utf-8") as f:
        return json.load(f)


def read_csv(path):
    with Path(path).open(
        encoding="utf-8", newline=""
    ) as f:
        return list(csv.DictReader(f))


def position_key(row):
    return (
        row["pdb_id"],
        row["label_asym_id"],
        row["label_seq_id"],
    )


def residue_key(row):
    return position_key(row) + (
        row["raw_component_id"],
    )


def unique_index(rows, key_function):
    result = {}

    for row in rows:
        key = key_function(row)

        require(
            key not in result,
            f"DUPLICATE_POLICY_KEY: {key}"
        )

        result[key] = row

    return result


def validate_aa(aa, context):
    require(
        isinstance(aa, str)
        and len(aa) == 1
        and aa in ALPHABET,
        f"INVALID_PROJECTED_AA: {context}: {aa!r}"
    )


def validate_common_policy(row):
    expected = {
        "policy_version": POLICY_VERSION,
        "policy_status": "FROZEN",
        "sequence_projection_rule_frozen": "TRUE",
        "preserve_polymer_position": "TRUE",
        "allow_sequence_expansion": "FALSE",
        "normalization_approved": "FALSE",
        "training_eligible": "FALSE",
    }

    for field, value in expected.items():
        require(
            row.get(field) == value,
            f"INVALID_POLICY_FIELD: {field}: "
            f"{row.get(field)!r} != {value!r}"
        )


class FrozenPolicyResolver:

    def __init__(self, root, chem_dir):

        self.root = Path(root).resolve()
        self.chem_dir = Path(chem_dir).resolve()

        self.freeze_path = (
            self.chem_dir / "01c_03_policy_freeze.json"
        )

        self.freeze_hash = sha256(self.freeze_path)

        require(
            self.freeze_hash == EXPECTED_FREEZE_HASH,
            "POLICY_FREEZE_HASH_MISMATCH"
        )

        self.freeze = read_json(self.freeze_path)

        require(
            self.freeze["freeze_version"] == POLICY_VERSION,
            "POLICY_FREEZE_VERSION_MISMATCH"
        )

        require(
            self.freeze["normalization_policy_frozen"] is True,
            "NORMALIZATION_POLICY_NOT_FROZEN"
        )

        self._verify_frozen_outputs()
        self._load_policies()
        self._validate_policies()

    # --------------------------------------
    # Frozen output verification
    # --------------------------------------

    def _verify_frozen_outputs(self):

        self.verified_outputs = {}

        for name, expected in (
            self.freeze["output_files"].items()
        ):

            path = (self.root / name).resolve()

            require(
                path.is_file(),
                f"FROZEN_OUTPUT_NOT_FOUND: {path}"
            )

            actual = sha256(path)

            require(
                actual == expected,
                f"FROZEN_OUTPUT_HASH_MISMATCH: {path}"
            )

            self.verified_outputs[path] = actual

        for name in POLICY_FILES.values():

            path = (self.chem_dir / name).resolve()

            require(
                path in self.verified_outputs,
                f"POLICY_FILE_NOT_IN_FREEZE: {path}"
            )

    # --------------------------------------
    # Policy loading
    # --------------------------------------

    def _load_policies(self):

        self.component = unique_index(
            read_csv(
                self.chem_dir / POLICY_FILES["component"]
            ),
            lambda r: r["raw_component_id"]
        )

        self.residue = unique_index(
            read_csv(
                self.chem_dir / POLICY_FILES["residue"]
            ),
            residue_key
        )

        self.position = unique_index(
            read_csv(
                self.chem_dir / POLICY_FILES["position"]
            ),
            position_key
        )

        self.representation = read_json(
            self.chem_dir / POLICY_FILES["representation"]
        )

        self.residue_components_by_position = defaultdict(set)

        for rk in self.residue:
            self.residue_components_by_position[
                rk[:3]
            ].add(rk[3])

    # --------------------------------------
    # Policy consistency validation
    # --------------------------------------

    def _validate_policies(self):

        expected_counts = (
            self.freeze["component_policy_count"],
            self.freeze["residue_specific_policy_count"],
            self.freeze["position_exception_count"],
        )

        actual_counts = (
            len(self.component),
            len(self.residue),
            len(self.position),
        )

        require(
            actual_counts == expected_counts == (83, 608, 1),
            f"POLICY_COUNT_MISMATCH: {actual_counts}"
        )

        representation = self.representation

        require(
            representation["policy_version"] == POLICY_VERSION,
            "REPRESENTATION_VERSION_MISMATCH"
        )

        require(
            representation["sequence_projection_priority"] == [
                "POSITION_EXCEPTION",
                "RESIDUE_SPECIFIC",
                "COMPONENT_DEFAULT",
            ],
            "PROJECTION_PRIORITY_MISMATCH"
        )

        sequence = representation["position_aligned_sequence"]

        require(
            frozenset(sequence["alphabet"]) == ALPHABET,
            "ALPHABET_MISMATCH"
        )

        require(
            sequence["characters_per_polymer_position"] == 1,
            "INVALID_POSITION_CHARACTER_COUNT"
        )

        require(
            sequence["allow_position_deletion"] is False
            and sequence["allow_sequence_expansion"] is False,
            "INVALID_SEQUENCE_POLICY"
        )

        constraints = representation[
            "policy_resolution_constraints"
        ]

        require(
            constraints["position_override_scope"]
            == "SEQUENCE_PROJECTION_ONLY",
            "INVALID_OVERRIDE_SCOPE"
        )

        require(
            constraints["unknown_component_policy"]
            == "FAIL_AND_REVIEW"
            and constraints["unregistered_component_alternative"]
            == "FAIL_AND_REVIEW",
            "INVALID_UNKNOWN_COMPONENT_POLICY"
        )

        for comp, row in self.component.items():

            validate_common_policy(row)

            validate_aa(
                row["position_aligned_aa"],
                comp
            )

            require(
                row["preserve_raw_component"] == "TRUE",
                f"RAW_COMPONENT_NOT_PRESERVED: {comp}"
            )

        for rk, row in self.residue.items():

            validate_common_policy(row)

            comp = rk[3]

            require(
                comp in self.component,
                f"UNREGISTERED_RESIDUE_COMPONENT: {rk}"
            )

            base = self.component[comp]

            require(
                row["base_position_aligned_aa"]
                == base["position_aligned_aa"],
                f"BASE_PROJECTION_MISMATCH: {rk}"
            )

            require(
                row["base_normalization_class"]
                == base["normalization_class"],
                f"BASE_CLASS_MISMATCH: {rk}"
            )

            require(
                row["preserve_raw_component"] == "TRUE",
                f"RAW_COMPONENT_NOT_PRESERVED: {rk}"
            )

            validate_aa(
                row["residue_position_aligned_aa"],
                rk
            )

        for pk, row in self.position.items():

            validate_common_policy(row)

            alternatives = row[
                "raw_component_alternatives"
            ].split("|")

            require(
                len(alternatives) >= 2
                and len(alternatives) == len(set(alternatives)),
                f"INVALID_EXCEPTION_ALTERNATIVES: {pk}"
            )

            require(
                set(alternatives).issubset(self.component),
                f"UNREGISTERED_EXCEPTION_COMPONENT: {pk}"
            )

            require(
                row["preserve_all_alternatives"] == "TRUE"
                and row["alternative_selection"] == "NONE",
                f"INVALID_ALTERNATIVE_POLICY: {pk}"
            )

            validate_aa(
                row["position_aligned_aa"],
                pk
            )

    # --------------------------------------
    # Position-level resolution
    # --------------------------------------

    def resolve_position(
        self,
        pdb_id,
        label_asym_id,
        label_seq_id,
        raw_components,
        *,
        entity_id=None,
    ):

        pk = (
            str(pdb_id),
            str(label_asym_id),
            str(label_seq_id),
        )

        require(
            all(v and v not in {".", "?"} for v in pk),
            f"INVALID_POSITION_KEY: {pk}"
        )

        require(
            pk[2].isascii()
            and pk[2].isdigit()
            and int(pk[2]) > 0,
            f"INVALID_LABEL_SEQ_ID: {pk}"
        )

        require(
            not isinstance(raw_components, str),
            f"COMPONENT_COLLECTION_REQUIRED: {pk}"
        )

        components = tuple(raw_components)

        require(
            len(components) > 0,
            f"EMPTY_COMPONENT_SET: {pk}"
        )

        require(
            all(
                isinstance(c, str)
                and c
                and c not in {".", "?"}
                for c in components
            ),
            f"INVALID_COMPONENT_ID: {pk}"
        )

        require(
            len(components) == len(set(components)),
            f"DUPLICATE_COMPONENT_INPUT: {pk}"
        )

        actual_set = set(components)

        unknown = actual_set - self.component.keys()

        require(
            not unknown,
            f"UNKNOWN_COMPONENT_FAIL_AND_REVIEW: "
            f"{pk}: {sorted(unknown)}"
        )

        required_components = (
            self.residue_components_by_position.get(pk, set())
        )

        require(
            required_components.issubset(actual_set),
            f"RESIDUE_POLICY_COMPONENT_MISMATCH: {pk}"
        )

        exception = self.position.get(pk)

        if exception is not None:

            expected_set = set(
                exception["raw_component_alternatives"].split("|")
            )

            require(
                actual_set == expected_set,
                f"EXCEPTION_ALTERNATIVE_SET_MISMATCH: "
                f"{pk}: expected={sorted(expected_set)} "
                f"actual={sorted(actual_set)}"
            )

        else:

            require(
                len(components) == 1,
                f"UNREGISTERED_ALTERNATIVE_FAIL_AND_REVIEW: "
                f"{pk}: {sorted(actual_set)}"
            )

        component_outputs = []

        for comp in sorted(components):

            rk = pk + (comp,)

            base = self.component[comp]
            specific = self.residue.get(rk)

            if specific is not None:

                expected_entity = specific.get("entity_id", "")

                if (
                    entity_id is not None
                    and expected_entity not in {"", ".", "?"}
                ):

                    require(
                        str(entity_id) == expected_entity,
                        f"RESIDUE_ENTITY_MISMATCH: {rk}"
                    )

                component_aa = specific[
                    "residue_position_aligned_aa"
                ]

                component_source = "RESIDUE_SPECIFIC"

                normalization_class = specific[
                    "residue_normalization_class"
                ]

                parent_candidate = specific[
                    "parent_aa_candidate"
                ]

                reason = specific[
                    "residue_policy_decision"
                ]

            else:

                component_aa = base["position_aligned_aa"]

                component_source = "COMPONENT_DEFAULT"

                normalization_class = base[
                    "normalization_class"
                ]

                parent_candidate = base[
                    "parent_aa_candidate"
                ]

                reason = base["normalization_class"]

            validate_aa(component_aa, rk)

            component_outputs.append({
                "raw_component_id": comp,
                "component_projection_aa": component_aa,
                "component_projection_source": component_source,
                "normalization_class": normalization_class,
                "parent_aa_candidate": parent_candidate,
                "projection_reason": reason,

                "component_policy": dict(base),

                "residue_specific_policy": (
                    dict(specific)
                    if specific is not None
                    else None
                ),

                "training_eligible": False,
            })

        if exception is not None:

            aa = exception["position_aligned_aa"]

            source = "POSITION_EXCEPTION"

            reason = exception["position_exception_class"]

        else:

            only = component_outputs[0]

            aa = only["component_projection_aa"]

            source = only["component_projection_source"]

            reason = only["projection_reason"]

        validate_aa(aa, pk)

        return {
            "pdb_id": pk[0],
            "label_asym_id": pk[1],
            "label_seq_id": pk[2],

            "entity_id": (
                str(entity_id)
                if entity_id is not None
                else None
            ),

            "position_aligned_aa": aa,
            "projection_source": source,
            "projection_reason": reason,

            "raw_component_alternatives": sorted(components),
            "component_alternative_count": len(components),

            "component_records": component_outputs,

            "position_exception_policy": (
                dict(exception)
                if exception is not None
                else None
            ),

            "policy_version": POLICY_VERSION,
            "policy_freeze_sha256": self.freeze_hash,

            "biological_precursor_verified": False,
            "coordinate_validation_status": "PENDING",
            "graph_node_eligibility_status": "PENDING_STRUCTURAL_QC",
            "training_eligible": False,
        }

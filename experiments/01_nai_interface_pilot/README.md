# Interface pilot

Start with 01_select_pilot.py and configs/pilot_v1.json. Check structure resolution and coordinate export before 03a contacts and 03b mapping. The pilot selected 20 distinct PDB entries in five groups of four, with four from DeepNano and 16 from SAbDab2.

Local source — outputs/selection/pilot_selection_summary.json

## Script index

This index is alphabetical. Check each script before execution. The second column lists direct environment lookups including optional ones. A dash means none detected.

| Script | Environment variables |
| --- | --- |
| [00_audit_inputs.py](scripts/00_audit_inputs.py) | — |
| [01_select_pilot.py](scripts/01_select_pilot.py) | — |
| [01a_profile_candidates.py](scripts/01a_profile_candidates.py) | — |
| [02a_structure_preflight.py](scripts/02a_structure_preflight.py) | — |
| [02b_mapping_assembly_audit.py](scripts/02b_mapping_assembly_audit.py) | — |
| [02b_verify_curated_vs_mmcif.py](scripts/02b_verify_curated_vs_mmcif.py) | — |
| [02c_enumerate_assembly_candidates.py](scripts/02c_enumerate_assembly_candidates.py) | — |
| [02c_validate_assembly_coordinates.py](scripts/02c_validate_assembly_coordinates.py) | — |
| [02d_01_validate_residue_mapping.py](scripts/02d_01_validate_residue_mapping.py) | — |
| [02d_02_export_canonical_coordinates.py](scripts/02d_02_export_canonical_coordinates.py) | — |
| [03a_extract_contact_distance.py](scripts/03a_extract_contact_distance.py) | — |
| [03b_01_structure_domain_scope_audit.py](scripts/03b_01_structure_domain_scope_audit.py) | — |
| [03b_01b_multidomain_partner_audit.py](scripts/03b_01b_multidomain_partner_audit.py) | — |
| [03b_01c_validate_multichain_partner_scope.py](scripts/03b_01c_validate_multichain_partner_scope.py) | — |
| [03b_01d_resolve_partner_entities.py](scripts/03b_01d_resolve_partner_entities.py) | — |
| [03b_01e_nanobody_antigen_copy_pairing_audit.py](scripts/03b_01e_nanobody_antigen_copy_pairing_audit.py) | — |
| [03b_02a_audit_original_annotation_links.py](scripts/03b_02a_audit_original_annotation_links.py) | — |
| [03b_02b_deepnano_sequence_structure_mapping.py](scripts/03b_02b_deepnano_sequence_structure_mapping.py) | — |
| [03b_02c_deepnano_contact_concordance.py](scripts/03b_02c_deepnano_contact_concordance.py) | — |

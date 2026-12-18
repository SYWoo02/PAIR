# QC revalidation

Start with 01_qc_pipeline_inventory.py and 02_mapping_exception_inventory.py. Steps 74–78 document the transition to primary V2. Of 3,314 records, 257 retained plus 533 added yielded 790 primary V2 records across 595 PDB entries. Another 2,462 went to review and 62 were held.

Local source — outputs/mapping_qc/78_primary_v2_assembly_summary.json

## Script index

This index is alphabetical. Check each script before execution. The second column lists direct environment lookups including optional ones. A dash means none detected.

| Script | Environment variables |
| --- | --- |
| [01_qc_pipeline_inventory.py](scripts/01_qc_pipeline_inventory.py) | — |
| [02_mapping_exception_inventory.py](scripts/02_mapping_exception_inventory.py) | — |
| [03_priority_coordinate_audit.py](scripts/03_priority_coordinate_audit.py) | — |
| [04_mapping_chain_presence_audit.py](scripts/04_mapping_chain_presence_audit.py) | — |
| [05_chain_identity_provenance_audit.py](scripts/05_chain_identity_provenance_audit.py) | — |
| [06_mapping_chain_coordinate_crosscheck.py](scripts/06_mapping_chain_coordinate_crosscheck.py) | — |
| [07_instance_chain_identity_audit.py](scripts/07_instance_chain_identity_audit.py) | — |
| [08_instance_identifier_provenance.py](scripts/08_instance_identifier_provenance.py) | — |
| [09_original_hchain_mmcif_audit.py](scripts/09_original_hchain_mmcif_audit.py) | — |
| [10_9dc3_chain_copy_entity_audit.py](scripts/10_9dc3_chain_copy_entity_audit.py) | — |
| [11_9dc3_chain_namespace_audit.py](scripts/11_9dc3_chain_namespace_audit.py) | — |
| [12_9dc3_alignment_tie_audit.py](scripts/12_9dc3_alignment_tie_audit.py) | — |
| [13_chain_order_invariance_audit.py](scripts/13_chain_order_invariance_audit.py) | — |
| [14_chain_resolver_v2_adjudication.py](scripts/14_chain_resolver_v2_adjudication.py) | — |
| [15_remaining_mapping_exception_triage.py](scripts/15_remaining_mapping_exception_triage.py) | — |
| [16_9axw_antigen_namespace_audit.py](scripts/16_9axw_antigen_namespace_audit.py) | — |
| [17_9axw_label_partner_candidate_audit.py](scripts/17_9axw_label_partner_candidate_audit.py) | — |
| [18_9axw_partner_geometry_diagnostic.py](scripts/18_9axw_partner_geometry_diagnostic.py) | — |
| [19_global_antigen_token_audit.py](scripts/19_global_antigen_token_audit.py) | — |
| [20_antigen_namespace_crosscheck.py](scripts/20_antigen_namespace_crosscheck.py) | — |
| [21_antigen_namespace_concordance.py](scripts/21_antigen_namespace_concordance.py) | — |
| [22_global_antigen_namespace_risk_audit.py](scripts/22_global_antigen_namespace_risk_audit.py) | — |
| [23_antigen_conflict_provenance_targets.py](scripts/23_antigen_conflict_provenance_targets.py) | — |
| [24_antigen_conflict_geometry_comparison.py](scripts/24_antigen_conflict_geometry_comparison.py) | — |
| [25_antigen_conflict_geometry_qc.py](scripts/25_antigen_conflict_geometry_qc.py) | — |
| [26_antigen_type_namespace_crosscheck.py](scripts/26_antigen_type_namespace_crosscheck.py) | — |
| [27_mixed_antigen_entity_audit.py](scripts/27_mixed_antigen_entity_audit.py) | — |
| [28_mixed_partner_completeness_audit.py](scripts/28_mixed_partner_completeness_audit.py) | — |
| [29_unresolved_component_pattern_audit.py](scripts/29_unresolved_component_pattern_audit.py) | — |
| [30_unresolved_structure_provenance.py](scripts/30_unresolved_structure_provenance.py) | — |
| [31_unresolved_cif_identifier_probe.py](scripts/31_unresolved_cif_identifier_probe.py) | — |
| [32_sabdab2_eligibility_manifest.py](scripts/32_sabdab2_eligibility_manifest.py) | — |
| [33_sabdab2_qc_overlap_audit.py](scripts/33_sabdab2_qc_overlap_audit.py) | — |
| [34_nb_antigen_joint_audit.py](scripts/34_nb_antigen_joint_audit.py) | — |
| [35_nb_resolver_v2_prejoin_audit.py](scripts/35_nb_resolver_v2_prejoin_audit.py) | — |
| [36_nb_resolver_v2_join_audit.py](scripts/36_nb_resolver_v2_join_audit.py) | — |
| [37_residue_qc_readiness.py](scripts/37_residue_qc_readiness.py) | — |
| [38_residue_mapping_integrity_audit.py](scripts/38_residue_mapping_integrity_audit.py) | — |
| [39_residue_readiness_exception_audit.py](scripts/39_residue_readiness_exception_audit.py) | — |
| [40_contact_geometry_pilot.py](scripts/40_contact_geometry_pilot.py) | — |
| [41_altloc_contact_sensitivity.py](scripts/41_altloc_contact_sensitivity.py) | — |
| [42_contact_pair_identity_and_full.py](scripts/42_contact_pair_identity_and_full.py) | — |
| [44_contact_full_exception_audit.py](scripts/44_contact_full_exception_audit.py) | — |
| [45_coordinate_gap_cause_audit.py](scripts/45_coordinate_gap_cause_audit.py) | — |
| [46_low_contact_partner_audit.py](scripts/46_low_contact_partner_audit.py) | — |
| [47_low_contact_alternative_partner_scan.py](scripts/47_low_contact_alternative_partner_scan.py) | — |
| [48_interface_local_missingness.py](scripts/48_interface_local_missingness.py) | — |
| [49_nb_missing_vh_position_audit.py](scripts/49_nb_missing_vh_position_audit.py) | — |
| [51_missing_anchor_graph_context.py](scripts/51_missing_anchor_graph_context.py) | — |
| [52_structural_readiness_manifest.py](scripts/52_structural_readiness_manifest.py) | — |
| [53_antigen_expansion_manifest.py](scripts/53_antigen_expansion_manifest.py) | — |
| [54_expansion_stratified_contact_pilot.py](scripts/54_expansion_stratified_contact_pilot.py) | — |
| [56_vh_identity_atom_audit.py](scripts/56_vh_identity_atom_audit.py) | — |
| [57_unk_contact_sensitivity_6o2a.py](scripts/57_unk_contact_sensitivity_6o2a.py) | — |
| [58_expansion_vh_completeness_screen.py](scripts/58_expansion_vh_completeness_screen.py) | — |
| [59_namespace_chain_entity_inventory.py](scripts/59_namespace_chain_entity_inventory.py) | — |
| [60_namespace_token_reconciliation.py](scripts/60_namespace_token_reconciliation.py) | — |
| [61_missing_antigen_token_audit.py](scripts/61_missing_antigen_token_audit.py) | — |
| [62_missing_token_entity_detail.py](scripts/62_missing_token_entity_detail.py) | — |
| [63_primary_v1_candidate_gate.py](scripts/63_primary_v1_candidate_gate.py) | — |
| [64_initial_vh_completeness_screen.py](scripts/64_initial_vh_completeness_screen.py) | — |
| [65_primary_vh_risk_triage.py](scripts/65_primary_vh_risk_triage.py) | — |
| [66_primary_hold_atom_audit.py](scripts/66_primary_hold_atom_audit.py) | — |
| [67_expansion_full_geometry_qc.py](scripts/67_expansion_full_geometry_qc.py) | — |
| [69_unified_interface_partner_readiness.py](scripts/69_unified_interface_partner_readiness.py) | — |
| [70_full_partner_provenance_screen.py](scripts/70_full_partner_provenance_screen.py) | — |
| [71_independent_partner_source_audit.py](scripts/71_independent_partner_source_audit.py) | — |
| [72_partner_ambiguity_contact_audit.py](scripts/72_partner_ambiguity_contact_audit.py) | — |
| [74_primary_v1_final_freeze.py](scripts/74_primary_v1_final_freeze.py) | — |
| [75_primary_v2_policy_audit.py](scripts/75_primary_v2_policy_audit.py) | — |
| [76_antigen_token_component_validation.py](scripts/76_antigen_token_component_validation.py) | — |
| [77_copy_aware_partner_evidence.py](scripts/77_copy_aware_partner_evidence.py) | — |
| [78_primary_v2_evidence_assembly.py](scripts/78_primary_v2_evidence_assembly.py) | — |

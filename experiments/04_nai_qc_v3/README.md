# V3 candidate freeze

Set V3 to this directory. Review pinned run directories and hashes before reuse. The 08H freeze consumes 07F eligibility, 08F splits and 08G-R1 filtering. Use 08g_pretraining_leakage_r1.py for this revision. The earlier 08G script is historical.

The 08G-R1 summary in outputs/08g_pretraining_leakage/run_20261208T174930_1186668/ records 7,364 exclusions from 51,529 PPIRef candidates, leaving 44,165. The NAI split contains 2,273 training, 284 validation and 284 test pairs. The 5 Å label file has 1,580,037 rows.

Model inputs and label masks still need validation. Observed negatives are conditional. The evaluation pool includes 13 pairs with incomplete iDist and one unknown sequence. Checks do not cover PPIRef CDR3 overlap or foundation-model pretraining overlap.

[Published snapshot](../../data_curation/outputs/) · [Summary](../../data_curation/outputs/summary.json)

Original run — outputs/08h_dataset_freeze/run_20261208T180910_1196559/summary.json

## Script index

This index is alphabetical. Check each script before execution. The second column lists direct environment lookups including optional ones. A dash means none detected.

| Script | Environment variables |
| --- | --- |
| [00f_01_structure_content_audit.py](scripts/00f_01_structure_content_audit.py) | — |
| [00f_02_structure_validation.py](scripts/00f_02_structure_validation.py) | — |
| [00f_03_source_registry_freeze.py](scripts/00f_03_source_registry_freeze.py) | — |
| [01a_ccd_reference_validation.py](scripts/01a_ccd_reference_validation.py) | — |
| [01b_polymer_component_inventory.py](scripts/01b_polymer_component_inventory.py) | — |
| [01c_01_grouped_parent_audit.py](scripts/01c_01_grouped_parent_audit.py) | — |
| [01c_02_special_component_context.py](scripts/01c_02_special_component_context.py) | — |
| [01c_03b_02_residue_specific_policy.py](scripts/01c_03b_02_residue_specific_policy.py) | CHEM, REG |
| [01c_03b_component_policy_construction.py](scripts/01c_03b_component_policy_construction.py) | CHEM, REG |
| [01c_03c_01_policy_validation.py](scripts/01c_03c_01_policy_validation.py) | CHEM, REG |
| [01c_03c_02a_remaining_context.py](scripts/01c_03c_02a_remaining_context.py) | CHEM, REG |
| [01c_03c_02b_02_chemical_adjudication.py](scripts/01c_03c_02b_02_chemical_adjudication.py) | CHEM, REG |
| [01c_03c_03a_integrated_policy_validation.py](scripts/01c_03c_03a_integrated_policy_validation.py) | CHEM, REG |
| [01c_03c_03b_normalization_policy_freeze.py](scripts/01c_03c_03b_normalization_policy_freeze.py) | CHEM, REG, V3 |
| [01d_02b_01c_test_frozen_policy_resolver.py](scripts/01d_02b_01c_test_frozen_policy_resolver.py) | CHEM, ROOT, V3 |
| [01d_02b_02a_polymer_extraction_audit.py](scripts/01d_02b_02a_polymer_extraction_audit.py) | CHEM, REG, ROOT, V3 |
| [01d_02b_02b_core_pilot_construction.py](scripts/01d_02b_02b_core_pilot_construction.py) | CHEM, REG, ROOT, V3 |
| [01d_02b_02c_independent_core_validation.py](scripts/01d_02b_02c_independent_core_validation.py) | CHEM, CORE, REG, ROOT, V3 |
| [01d_02b_03a_observation_mapping_source_audit.py](scripts/01d_02b_03a_observation_mapping_source_audit.py) | CHEM, CORE, REG, ROOT |
| [01d_02b_03b_atom_observation_registry.py](scripts/01d_02b_03b_atom_observation_registry.py) | CHEM, CORE, REG, ROOT, V3 |
| [01d_02b_03c_01_author_mapping_difference_audit.py](scripts/01d_02b_03c_01_author_mapping_difference_audit.py) | CORE, OBS, REG, ROOT |
| [01d_02b_03c_02_author_mapping_registry.py](scripts/01d_02b_03c_02_author_mapping_registry.py) | CHEM, CORE, OBS, REG, ROOT, V3 |
| [01d_02b_03d_01_registry_inspection.py](scripts/01d_02b_03d_01_registry_inspection.py) | CORE, MAP, OBS, ROOT |
| [01d_02b_03d_02_independent_observation_validation.py](scripts/01d_02b_03d_02_independent_observation_validation.py) | CHEM, CORE, OBS, REG, ROOT, V3 |
| [01d_02b_03d_03_04_independent_mapping_validation.py](scripts/01d_02b_03d_03_04_independent_mapping_validation.py) | CHEM, CORE, MAP, OBS, REG, ROOT, V3 |
| [01d_02b_04b_evidence_chain_registry.py](scripts/01d_02b_04b_evidence_chain_registry.py) | CHEM, CORE, MAP, REG, ROOT |
| [01d_02c_integrated_pilot_validation.py](scripts/01d_02c_integrated_pilot_validation.py) | CHEM, CORE, EVID, MAP, OBS, REG, ROOT |
| [01d_03a_full_core_construction.py](scripts/01d_03a_full_core_construction.py) | CHEM, REG, ROOT, V3 |
| [01d_03b_full_auxiliary.py](scripts/01d_03b_full_auxiliary.py) | CHEM, FULL_CORE, ROOT, V3 |
| [01d_03b_modification_scope_preflight.py](scripts/01d_03b_modification_scope_preflight.py) | CHEM, ROOT, SCRIPT, V3 |
| [01d_03b_serialized_output_check.py](scripts/01d_03b_serialized_output_check.py) | AUX, ROOT |
| [01d_03c_full_independent_validation.py](scripts/01d_03c_full_independent_validation.py) | — |
| [01d_03d_targeted_validation_closure.py](scripts/01d_03d_targeted_validation_closure.py) | — |
| [01e_02_sequence_chemical_audit.py](scripts/01e_02_sequence_chemical_audit.py) | AUDIT, CHEM, FULL_CORE, REG, ROOT, V3 |
| [01e_03c_integrated_special_residue_audit.py](scripts/01e_03c_integrated_special_residue_audit.py) | AUDIT, CHEM, ROOT, V3 |
| [01e_04_integrated_audit_registry_freeze.py](scripts/01e_04_integrated_audit_registry_freeze.py) | AUDIT, CHEM, FULL_AUX, FULL_CORE, REG, ROOT, V3, VALID |
| [02a_02b_01_sequence_discrepancy_profile.py](scripts/02a_02b_01_sequence_discrepancy_profile.py) | ROOT, V3 |
| [02a_02b_02_subsequence_chemical_reconstruction.py](scripts/02a_02b_02_subsequence_chemical_reconstruction.py) | V3 |
| [02a_source_chain_resolution.py](scripts/02a_source_chain_resolution.py) | ROOT |
| [02b_01_anarcii_targeted_pilot.py](scripts/02b_01_anarcii_targeted_pilot.py) | PILOT, V3 |
| [02b_02_anarcii_full_numbering.py](scripts/02b_02_anarcii_full_numbering.py) | NUMBERING, V3 |
| [02c_01_physical_domain_mapping.py](scripts/02c_01_physical_domain_mapping.py) | DOMAIN, FULL_CORE, MAP_OUT, NUMBERING, V3 |
| [02c_02a_02_domain_ambiguity_resolution.py](scripts/02c_02a_02_domain_ambiguity_resolution.py) | PHYSICAL, RECOVERY, SOURCE_MAP |
| [02c_02a_03a_02_constrained_correspondence.py](scripts/02c_02a_03a_02_constrained_correspondence.py) | DOMAIN, SB_CONSTRAINED, SB_RECOVERY |
| [02c_02a_03a_sabdab2_provenance_recovery.py](scripts/02c_02a_03a_sabdab2_provenance_recovery.py) | DOMAIN, FULL_CORE, PHYSICAL, RECOVERY, ROOT, SB_RECOVERY, SOURCE_MAP |
| [02c_02a_03b_01_deepnano_reconstruction.py](scripts/02c_02a_03b_01_deepnano_reconstruction.py) | DN_RECOVERY, DOMAIN, FULL_CORE, PHYSICAL, RECOVERY, SOURCE_MAP |
| [02c_02a_03b_02_deepnano_boundary.py](scripts/02c_02a_03b_02_deepnano_boundary.py) | DN_BOUNDARY, DN_RECOVERY, DOMAIN, FULL_CORE, PHYSICAL, RECOVERY, ROOT |
| [02c_02a_04_integrated_evidence.py](scripts/02c_02a_04_integrated_evidence.py) | DN_BOUNDARY, DN_RECOVERY, DOMAIN_MAP, INTEGRATED, PHYSICAL, RECOVERY, SB_RECOVERY, SOURCE_MAP |
| [02c_02a_source_domain_correspondence.py](scripts/02c_02a_source_domain_correspondence.py) | DOMAIN, FULL_CORE, PHYSICAL, SOURCE_MAP |
| [02c_02b_vhh_identity_adjudication.py](scripts/02c_02b_vhh_identity_adjudication.py) | FULL_AUX, IDENTITY, INTEGRATED, PHYSICAL |
| [03_domain_structural_qc.py](scripts/03_domain_structural_qc.py) | DOMAIN_MAP, PHYSICAL, REG, ROOT, STRUCT_QC, V3 |
| [03b_reference_geometry_validation.py](scripts/03b_reference_geometry_validation.py) | MON_LIB, QC, REF_QC |
| [03c_polymer_context_geometry_correction.py](scripts/03c_polymer_context_geometry_correction.py) | CORR, MON_LIB, QC |
| [04a_source_domain_partner_linkage.py](scripts/04a_source_domain_partner_linkage.py) | CORR, DOMAIN, IDENTITY, INTEGRATED, PARTNER_A, QC, REG |
| [04b_antigen_identity_validation.py](scripts/04b_antigen_identity_validation.py) | FULL_CORE, PARTNER_A, PARTNER_B, PHYSICAL, REG, ROOT |
| [04c_biological_assembly_validation.py](scripts/04c_biological_assembly_validation.py) | PARTNER_B, PARTNER_C, REG, ROOT |
| [04d_physical_interaction_evidence.py](scripts/04d_physical_interaction_evidence.py) | ROOT |
| [04e_integrated_partner_adjudication.py](scripts/04e_integrated_partner_adjudication.py) | ROOT |
| [05_interface_extraction_characterization.py](scripts/05_interface_extraction_characterization.py) | ROOT |
| [05v_extended_validation.py](scripts/05v_extended_validation.py) | ROOT |
| [05v_structure_validation.py](scripts/05v_structure_validation.py) | ROOT |
| [06_completion.py](scripts/06_completion.py) | ROOT, V3 |
| [06_integrated_label_reliability.py](scripts/06_integrated_label_reliability.py) | V3 |
| [06r_label_policy_refinement.py](scripts/06r_label_policy_refinement.py) | V3 |
| [07_final_adjudication.py](scripts/07_final_adjudication.py) | V3 |
| [07f_final_eligibility.py](scripts/07f_final_eligibility.py) | V3 |
| [08b_prepare_sequences.py](scripts/08b_prepare_sequences.py) | ROOT, V3 |
| [08c2_cdr_and_ag_recovery.py](scripts/08c2_cdr_and_ag_recovery.py) | SEQ, SIM, V3 |
| [08c_mmseqs_similarity.py](scripts/08c_mmseqs_similarity.py) | MMSEQS, SEQ, V3 |
| [08d_interface_idist.py](scripts/08d_interface_idist.py) | IDIST_WORKERS, ROOT |
| [08e1_idist_component_analysis.py](scripts/08e1_idist_component_analysis.py) | IDIST_RUN, SEQ, V3 |
| [08e2_integrated_clustering.py](scripts/08e2_integrated_clustering.py) | IDIST_RUN, V3 |
| [08f_dataset_split.py](scripts/08f_dataset_split.py) | IDIST_RUN, V3 |
| [08g_pretraining_leakage.py](scripts/08g_pretraining_leakage.py) | IDIST_RUN, ROOT, V3 |
| [08g_pretraining_leakage_r1.py](scripts/08g_pretraining_leakage_r1.py) | IDIST_RUN, ROOT, V3 |
| [08h_dataset_freeze.py](scripts/08h_dataset_freeze.py) | V3 |
| [core_registry_builder.py](scripts/lib/core_registry_builder.py) | — |
| [frozen_policy_resolver.py](scripts/lib/frozen_policy_resolver.py) | — |
| [polymer_position_extractor.py](scripts/lib/polymer_position_extractor.py) | — |

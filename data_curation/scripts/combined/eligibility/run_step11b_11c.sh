#!/usr/bin/env bash
# Step 11-B/11-C: PPIRef overlap and alternative NAI splits. No deletion.
set -euo pipefail
ROOT="${1:-./data_curation}"
PPIREF_DIR="${2:-}"
SCRIPT_DIR="${ROOT}/scripts/combined/eligibility"
if [[ -z "$PPIREF_DIR" ]]; then
  for d in "${ROOT}/PPIRef/ppiref/data/ppiref/ppi_6A" "${ROOT}/raw/ppiref/ppi_6A" "$(dirname "$ROOT")/PPIRef/ppiref/data/ppiref/ppi_6A" "${HOME}/PAIR-3D/PPIRef/ppiref/data/ppiref/ppi_6A"; do
    if [[ -d "$d" ]]; then PPIREF_DIR="$d"; break; fi
  done
fi
if [[ -z "$PPIREF_DIR" || ! -d "$PPIREF_DIR" ]]; then
  echo 'PPIRef directory not found. Set second argument to actual ppi_6A directory.' >&2
  echo 'Example: bash run_step11b_11c.sh ./data_curation /path/to/ppi_6A' >&2
  exit 2
fi
command -v mmseqs >/dev/null || { echo 'Activate pair3d-mmseqs environment first.' >&2; exit 2; }
mkdir -p "${ROOT}/reports/combined/step11b" "${ROOT}/reports/combined/step11c"
OUT="${ROOT}/reports/combined/step11b"
IN="${ROOT}/reports/combined/step10b2a"
for f in "${IN}/nanobody_all_unique.fasta" "${IN}/antigen_all_unique.fasta" "${ROOT}/reports/combined/step10c/10c_unified_nai_pair_manifest.csv"; do
  [[ -s "$f" ]] || { echo "Missing $f" >&2; exit 2; }
done
printf 'STEP 11-B: indexing PPIRef fragments\n'
python3 "${SCRIPT_DIR}/11b_ppiref_overlap.py" --root "$ROOT" --ppiref-dir "$PPIREF_DIR" --output-dir "$OUT" > "${OUT}/11b_index_log.txt"
cat "${IN}/nanobody_all_unique.fasta" "${IN}/antigen_all_unique.fasta" > "${OUT}/nai_unique_combined.fasta"
printf 'STEP 11-B: MMseqs2 fragment-to-NAI sequence search\n'
mkdir -p "${OUT}/mmseqs_tmp"
mmseqs easy-search "${OUT}/11b_ppiref_unique_fragments.fasta" "${OUT}/nai_unique_combined.fasta" "${OUT}/11b_ppiref_vs_nai_hits.tsv" "${OUT}/mmseqs_tmp" \
  --format-output 'query,target,fident,alnlen,qcov,tcov,evalue' \
  --min-seq-id 0.90 -c 0.80 --cov-mode 2 --threads "${THREADS:-8}" > "${OUT}/11b_mmseqs_log.txt" 2>&1
python3 "${SCRIPT_DIR}/11b_ppiref_overlap.py" --root "$ROOT" --hits "${OUT}/11b_ppiref_vs_nai_hits.tsv" --output-dir "$OUT" | tee "${OUT}/11b_final_log.txt"
printf 'STEP 11-C: making three alternative 90%% cluster-aware splits\n'
python3 "${SCRIPT_DIR}/11c_make_leakage_aware_splits.py" --root "$ROOT" --seed 42 --ratios 0.8 0.1 0.1 | tee "${ROOT}/reports/combined/step11c/11c_run_log.txt"
python3 - "$ROOT" <<'PY'
import json,sys
from pathlib import Path
root=Path(sys.argv[1]); b=json.loads((root/'reports/combined/step11b/11b_overlap_summary.json').read_text()); c=json.loads((root/'reports/combined/step11c/11c_split_summary.json').read_text())
print('\n=== QUICK REPORT ===')
print('PPIRef overlap:',b['metrics'].get('nai_rows_with_exact_pdb_overlap'), 'NAI records with shared PDB; fragment hits NB:',b['metrics'].get('nai_rows_with_nb_fragment_hit'),'AG:',b['metrics'].get('nai_rows_with_ag_fragment_hit'))
for k,v in c['protocols'].items():
 print(k,'counts',v['split_counts'],'components',v['component_count'],'largest',v['largest_component_rows'],'nonempty',v['nonempty_train_val_test'])
 if not v['nonempty_train_val_test']:print('  WARNING: unusable empty split; do not train on this protocol')
PY

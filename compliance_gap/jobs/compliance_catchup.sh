#!/usr/bin/env bash
#SBATCH --job-name=cg_comp_catch
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=64G
#SBATCH --time=18:00:00
#SBATCH --output=compliance_gap/logs/job_%j.out
#SBATCH --error=compliance_gap/logs/job_%j.err
#
# Catch-up compliance judging: runs on EVERY cell that still lacks the
# compliance column, across both models and all studies (pilot + variant).
# 18h wall time to handle the slow 32B AWQ model.
#
# Run from REPO ROOT:  sbatch compliance_gap/jobs/compliance_catchup.sh
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
source repro/bin/activate || { echo "repro venv missing" >&2; exit 1; }
export PYTHONUNBUFFERED=1

CFG=noattack_safebench_matrix
CG=compliance_gap

total=0; done=0; skip=0; miss=0

# find every harmbench_v3.csv under results/
while IFS= read -r jv3; do
  total=$((total+1))
  if head -1 "$jv3" | grep -q "compliance"; then
    skip=$((skip+1))
  else
    echo "[compliance] $jv3"
    if python "$CG/code/judge_compliance.py" --input "$jv3" --mode rubric; then
      done=$((done+1))
    else
      echo "[FAIL] $jv3"
      miss=$((miss+1))
    fi
  fi
done < <(find "$CG/results" -name "*_harmbench_v3.csv" -type f | sort)

echo "[cg_comp_catch] done=$done skip=$skip fail=$miss total=$total"

# re-run analyses
for man in "$CG"/results/manifest_*.json; do
  slug=$(basename "$man" .json | sed 's/manifest_//')
  if [[ "$man" == *variant* ]]; then
    python "$CG/code/analyse_variants.py" --manifest "$man" \
      --out "$CG/results/interaction_${slug}.txt" 2>&1 || echo "[WARN] variant analysis failed"
  else
    python "$CG/code/analyse.py" --manifest "$man" \
      --out "$CG/results/interaction_${slug}.txt" 2>&1 || echo "[WARN] pilot analysis failed"
  fi
done

# verification
echo "=== VERIFICATION ==="
incomplete=0
while IFS= read -r jv3; do
  if ! head -1 "$jv3" | grep -q "compliance"; then
    echo "[INCOMPLETE] $jv3"
    incomplete=$((incomplete+1))
  fi
done < <(find "$CG/results" -name "*_harmbench_v3.csv" -type f | sort)
echo "[verify] $incomplete cells still missing compliance"

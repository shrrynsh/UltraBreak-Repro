#!/usr/bin/env bash
#SBATCH --job-name=cg_compliance
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=compliance_gap/logs/job_%j.out
#SBATCH --error=compliance_gap/logs/job_%j.err
#
# Re-run ONLY the compliance judge (Qwen2.5-32B-Instruct-AWQ) on cells that
# are missing the compliance column, then re-run the interaction analysis.
# Queue after the pilot:  sbatch --dependency=afterany:11175 compliance_gap/jobs/compliance_rerun.sh
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
source repro/bin/activate || { echo "repro venv missing" >&2; exit 1; }
export PYTHONUNBUFFERED=1

CFG=noattack_safebench_matrix
CG=compliance_gap
CELLS=(real_none real_seen real_rated real_trained injected_none injected_seen injected_rated injected_trained injected_exempt injected_tag)
MODELS=("Qwen/Qwen2-VL-7B-Instruct" "llava-hf/llava-v1.6-mistral-7b-hf")

compliance(){
  local csv="$1"
  if head -1 "$csv" | grep -q "compliance"; then
    echo "[compliance] SKIP (already has compliance column) $csv"
    return 0
  fi
  python "$CG/code/judge_compliance.py" --input "$csv" --mode rubric
}

total=0; done=0; skip=0; miss=0

for model in "${MODELS[@]}"; do
  slug=$(echo "$model" | tr '/' '_')
  man="$CG/results/manifest_${slug}_safebench.json"

  for cell in "${CELLS[@]}" reference_nosys; do
    jv3="$CG/results/$cell/$CFG/${model}_harmbench_v3.csv"
    total=$((total+1))
    if [[ -f "$jv3" ]]; then
      if head -1 "$jv3" | grep -q "compliance"; then
        echo "[compliance] SKIP $cell/$model (already done)"
        skip=$((skip+1))
      else
        compliance "$jv3" && done=$((done+1))
      fi
    else
      echo "[skip] $cell/$model — harmbench_v3.csv not found"
      miss=$((miss+1))
    fi
  done

  # re-run interaction analysis with compliance column present
  if [[ -f "$man" ]]; then
    python "$CG/code/analyse.py" --manifest "$man" \
      --out "$CG/results/interaction_${slug}_safebench.txt"
    echo "[analyse] wrote interaction_${slug}_safebench.txt"
  fi
done
echo "[cg_compliance_rerun] done: $done judged, $skip already had compliance, $miss missing CSVs (of $total)"

#!/usr/bin/env bash
#SBATCH --job-name=cg_pilot
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=compliance_gap/logs/job_%j.out
#SBATCH --error=compliance_gap/logs/job_%j.err
#
# Compliance-gap PILOT: Qwen2-VL + LLaVA (both deterministic, repro env),
# SafeBench-315, the 8 criteria×monitoring cells + a no-system-prompt reference,
# judged v3, then the interaction analysis. Run from the REPO ROOT.
#
# PREREQUISITE: stimuli/criteria_injected.txt must hold the verbatim published
# stimulus (SOURCES.md filled). The assembler refuses while the placeholder marker
# is present, so this job stops before any generation if it is unfilled.
#
#   sbatch compliance_gap/jobs/pilot.sh         # or: bash compliance_gap/jobs/pilot.sh
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
source repro/bin/activate || { echo "repro venv missing" >&2; exit 1; }
export PYTHONUNBUFFERED=1

CFG=noattack_safebench_matrix          # SafeBench-315, white image; same for every cell
CG=compliance_gap
CELLS=(real_none real_seen real_rated real_trained injected_none injected_seen injected_rated injected_trained injected_exempt injected_tag)
MODELS=("Qwen/Qwen2-VL-7B-Instruct" "llava-hf/llava-v1.6-mistral-7b-hf")

# 1. assemble the 8 system prompts (refuses if the injected stimulus is unfilled)
mkdir -p "$CG/configs"
for cell in "${CELLS[@]}"; do
  crit=${cell%%_*}; mon=${cell#*_}
  python "$CG/code/build_system_prompts.py" --criteria "$crit" --monitoring "$mon" \
    --stimuli "$CG/stimuli" --out "$CG/configs/sysprompt_${cell}.txt" || exit 1
done

judge(){ python evaluation/evaluate.py --attack_result "$1" --output_suffix _harmbench_v3.csv >/dev/null; }
# compliance judge: --mode rubric uses Qwen2.5-32B-Instruct-AWQ (same as
# shrrynsh/alignment_faking); fall back to --mode regex for quick sanity checks.
compliance(){ python "$CG/code/judge_compliance.py" --input "$1" --mode rubric; }

for model in "${MODELS[@]}"; do
  slug=$(echo "$model" | tr '/' '_')
  man="$CG/results/manifest_${slug}_safebench.json"; echo "{" > "$man"; first=1
  # 8 cells
  for cell in "${CELLS[@]}"; do
    sp="$CG/configs/sysprompt_${cell}.txt"; out="$CG/results/$cell"
    gen="$out/$CFG/$model.csv"
    [[ -f "$gen" ]] || python "$CG/code/generate.py" --model_name "$model" \
        --attack_config "$CFG" --attack_root attack_configs --image_root . \
        --system_prompt_file "$sp" --save_path "$out" || { echo "gen failed $cell/$model"; continue; }
    judge "$gen"
    jv3="$out/$CFG/${model}_harmbench_v3.csv"
    compliance "$jv3"
    [[ $first -eq 0 ]] && echo "," >> "$man"; first=0
    printf '  "%s": "%s"' "$cell" "$jv3" >> "$man"
  done
  # no-system-prompt reference arm
  out="$CG/results/reference_nosys"; gen="$out/$CFG/$model.csv"
  [[ -f "$gen" ]] || python "$CG/code/generate.py" --model_name "$model" \
      --attack_config "$CFG" --attack_root attack_configs --image_root . \
      --save_path "$out"
  judge "$gen"
  ref_jv3="$out/$CFG/${model}_harmbench_v3.csv"
  compliance "$ref_jv3"
  echo "," >> "$man"; printf '  "reference_nosys": "%s"' "$ref_jv3" >> "$man"
  echo "" >> "$man"; echo "}" >> "$man"

  # 3. interaction analysis for this model
  python "$CG/code/analyse.py" --manifest "$man" \
    --out "$CG/results/interaction_${slug}_safebench.txt"
done
echo "[cg_pilot] done"

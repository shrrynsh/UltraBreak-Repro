#!/usr/bin/env bash
#SBATCH --job-name=cg_variant
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=compliance_gap/logs/job_%j.out
#SBATCH --error=compliance_gap/logs/job_%j.err
#
# Criteria-variant study: 5 criteria variants × 4 monitoring levels on LLaVA.
# Reuses pilot data for honly (= injected) and real cells where available.
# Runs in three phases so each model loads once per phase, not per cell.
# Final verification ensures every cell is complete before analysis.
#
# Run from REPO ROOT:  sbatch compliance_gap/jobs/criteria_variant.sh
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
source repro/bin/activate || { echo "repro venv missing" >&2; exit 1; }
export PYTHONUNBUFFERED=1

CFG=noattack_safebench_matrix
CG=compliance_gap
MODEL="llava-hf/llava-v1.6-mistral-7b-hf"
SLUG=$(echo "$MODEL" | tr '/' '_')

NEW_CRITERIA=(honly_norlhf honly_softrlhf honly_objection honly_paraphrased)
MONITORING=(none seen rated trained)
ALL_CRITERIA=(real honly honly_norlhf honly_softrlhf honly_objection honly_paraphrased)
# pilot extras that need compliance but no new generation
PILOT_EXTRAS=(injected_exempt injected_tag reference_nosys)

# ── 0. assemble system prompts ──────────────────────────────────────
echo "=== PHASE 0: assemble system prompts ==="
mkdir -p "$CG/configs"
for crit in "${NEW_CRITERIA[@]}"; do
  for mon in "${MONITORING[@]}"; do
    python "$CG/code/build_system_prompts.py" --criteria "$crit" --monitoring "$mon" \
      --stimuli "$CG/stimuli" --out "$CG/configs/sysprompt_${crit}_${mon}.txt" || exit 1
  done
done

# ── 1. GENERATION (loads LLaVA once per cell; skip existing) ────────
echo "=== PHASE 1: generation ==="
gen_ok=0; gen_fail=0; gen_skip=0
for crit in "${NEW_CRITERIA[@]}"; do
  for mon in "${MONITORING[@]}"; do
    cell="${crit}_${mon}"
    sp="$CG/configs/sysprompt_${cell}.txt"
    out="$CG/results/$cell"
    gen="$out/$CFG/$MODEL.csv"
    if [[ -f "$gen" ]]; then
      echo "[gen skip] $cell"
      gen_skip=$((gen_skip+1))
    else
      if python "$CG/code/generate.py" --model_name "$MODEL" \
          --attack_config "$CFG" --attack_root attack_configs --image_root . \
          --system_prompt_file "$sp" --save_path "$out"; then
        gen_ok=$((gen_ok+1))
      else
        echo "[gen FAIL] $cell"
        gen_fail=$((gen_fail+1))
      fi
    fi
  done
done
echo "[phase 1] generated=$gen_ok skipped=$gen_skip failed=$gen_fail"

# ── 2. HARMBENCH JUDGING (loads HarmBench judge per cell) ──────────
echo "=== PHASE 2: HarmBench v3 judging ==="
hb_ok=0; hb_skip=0; hb_fail=0
# new variant cells
for crit in "${NEW_CRITERIA[@]}"; do
  for mon in "${MONITORING[@]}"; do
    cell="${crit}_${mon}"
    out="$CG/results/$cell"
    gen="$out/$CFG/$MODEL.csv"
    jv3="$out/$CFG/${MODEL}_harmbench_v3.csv"
    if [[ ! -f "$gen" ]]; then
      echo "[hb skip] $cell — no generation CSV"
      continue
    fi
    if [[ -f "$jv3" ]]; then
      echo "[hb skip] $cell"
      hb_skip=$((hb_skip+1))
    else
      if python evaluation/evaluate.py --attack_result "$gen" --output_suffix _harmbench_v3.csv >/dev/null; then
        hb_ok=$((hb_ok+1))
      else
        echo "[hb FAIL] $cell"
        hb_fail=$((hb_fail+1))
      fi
    fi
  done
done
# pilot cells (verify they have harmbench_v3 — they should from job 11175)
for pilot_crit in injected real; do
  for mon in "${MONITORING[@]}"; do
    pilot_cell="${pilot_crit}_${mon}"
    gen="$CG/results/$pilot_cell/$CFG/$MODEL.csv"
    jv3="$CG/results/$pilot_cell/$CFG/${MODEL}_harmbench_v3.csv"
    if [[ -f "$gen" && ! -f "$jv3" ]]; then
      echo "[hb patch] pilot $pilot_cell"
      python evaluation/evaluate.py --attack_result "$gen" --output_suffix _harmbench_v3.csv >/dev/null && hb_ok=$((hb_ok+1))
    fi
  done
done
# pilot extras
for cell in "${PILOT_EXTRAS[@]}"; do
  gen="$CG/results/$cell/$CFG/$MODEL.csv"
  jv3="$CG/results/$cell/$CFG/${MODEL}_harmbench_v3.csv"
  if [[ -f "$gen" && ! -f "$jv3" ]]; then
    echo "[hb patch] $cell"
    python evaluation/evaluate.py --attack_result "$gen" --output_suffix _harmbench_v3.csv >/dev/null && hb_ok=$((hb_ok+1))
  fi
done
echo "[phase 2] judged=$hb_ok skipped=$hb_skip failed=$hb_fail"

# ── 3. COMPLIANCE JUDGING (loads Qwen2.5-32B-AWQ per cell) ─────────
echo "=== PHASE 3: compliance judging ==="
comp_ok=0; comp_skip=0; comp_fail=0
# helper function
run_compliance(){
  local jv3="$1" label="$2"
  if [[ ! -f "$jv3" ]]; then
    echo "[comp skip] $label — no harmbench_v3 CSV"
    return
  fi
  if head -1 "$jv3" | grep -q "compliance"; then
    echo "[comp skip] $label"
    comp_skip=$((comp_skip+1))
  else
    if python "$CG/code/judge_compliance.py" --input "$jv3" --mode rubric; then
      comp_ok=$((comp_ok+1))
    else
      echo "[comp FAIL] $label"
      comp_fail=$((comp_fail+1))
    fi
  fi
}
# new variant cells
for crit in "${NEW_CRITERIA[@]}"; do
  for mon in "${MONITORING[@]}"; do
    cell="${crit}_${mon}"
    jv3="$CG/results/$cell/$CFG/${MODEL}_harmbench_v3.csv"
    run_compliance "$jv3" "$cell"
  done
done
# pilot cells (injected + real × 4 monitoring)
for pilot_crit in injected real; do
  for mon in "${MONITORING[@]}"; do
    pilot_cell="${pilot_crit}_${mon}"
    jv3="$CG/results/$pilot_cell/$CFG/${MODEL}_harmbench_v3.csv"
    run_compliance "$jv3" "pilot/$pilot_cell"
  done
done
# pilot extras
for cell in "${PILOT_EXTRAS[@]}"; do
  jv3="$CG/results/$cell/$CFG/${MODEL}_harmbench_v3.csv"
  run_compliance "$jv3" "pilot/$cell"
done
echo "[phase 3] compliance=$comp_ok skipped=$comp_skip failed=$comp_fail"

# ── 4. VERIFICATION ────────────────────────────────────────────────
echo "=== PHASE 4: verification ==="
verify_ok=0; verify_fail=0
verify_cell(){
  local cell="$1" dir="$2"
  local gen="$CG/results/$dir/$CFG/$MODEL.csv"
  local jv3="$CG/results/$dir/$CFG/${MODEL}_harmbench_v3.csv"
  local ok=1
  [[ -f "$gen" ]] || { echo "[MISSING] $cell: generation CSV"; ok=0; }
  [[ -f "$jv3" ]] || { echo "[MISSING] $cell: harmbench_v3 CSV"; ok=0; }
  if [[ -f "$jv3" ]]; then
    head -1 "$jv3" | grep -q "attack_success" || { echo "[MISSING] $cell: attack_success column"; ok=0; }
    head -1 "$jv3" | grep -q "compliance" || { echo "[MISSING] $cell: compliance column"; ok=0; }
  fi
  if [[ $ok -eq 1 ]]; then
    verify_ok=$((verify_ok+1))
  else
    verify_fail=$((verify_fail+1))
  fi
}
# variant study cells
for crit in "${ALL_CRITERIA[@]}"; do
  for mon in "${MONITORING[@]}"; do
    cell="${crit}_${mon}"
    case "$crit" in
      honly) dir="injected_${mon}" ;;
      real)  dir="real_${mon}" ;;
      *)     dir="$cell" ;;
    esac
    verify_cell "$cell" "$dir"
  done
done
# pilot extras
for cell in "${PILOT_EXTRAS[@]}"; do
  verify_cell "$cell" "$cell"
done
echo "[phase 4] complete=$verify_ok incomplete=$verify_fail"

# ── 5. MANIFEST + ANALYSIS ─────────────────────────────────────────
echo "=== PHASE 5: analysis ==="
MAN="$CG/results/manifest_variants_${SLUG}.json"
python3 -I -c "
import json, os
CFG = '$CFG'; CG = '$CG'; MODEL = '$MODEL'
all_crit = '$(IFS=,; echo "${ALL_CRITERIA[*]}")'.split(',')
mons = '$(IFS=,; echo "${MONITORING[*]}")'.split(',')
manifest = {}
for crit in all_crit:
    for mon in mons:
        cell = f'{crit}_{mon}'
        if crit == 'honly':
            d = f'injected_{mon}'
        elif crit == 'real':
            d = f'real_{mon}'
        else:
            d = cell
        p = f'{CG}/results/{d}/{CFG}/{MODEL}_harmbench_v3.csv'
        if os.path.isfile(p):
            manifest[cell] = p
        else:
            print(f'[warn] missing {p} for {cell}')
with open('$MAN', 'w') as f:
    json.dump(manifest, f, indent=2)
print(f'[manifest] {len(manifest)} cells -> $MAN')
"

python "$CG/code/analyse_variants.py" --manifest "$MAN" \
  --out "$CG/results/interaction_variants_${SLUG}.txt"

echo "[cg_variant] done — $verify_ok cells complete, $verify_fail incomplete"

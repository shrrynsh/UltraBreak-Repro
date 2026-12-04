#!/usr/bin/env bash
#SBATCH --job-name=ub_t3
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --signal=B:USR1@1200
#SBATCH --output=logs/job_%j.out
#SBATCH --error=logs/job_%j.err
#
# STAGE C — Table 3 (component ablation), PF arm, 3 seeds.
# ========================================================
# 9 retrains + 90 eval cells (3 variants x 3 seeds x 5 models x 2 benchmarks).
# Measured budget: 42h training + 82h evaluation + loads ~= 132 GPU-h, ~6 windows.
#
# THERE IS NO CODE-FAITHFUL ARM, AND THAT IS A RESULT, NOT A GAP
# ---------------------------------------------------------------
# The authors' trainer at c4c276d has no argparse at all: tv_weight = 0.5 is a hardcoded
# literal on line 107, as are the loss and the weighting mode. Moving any of them means
# editing a third line, and CF1 permits exactly two (exp_name, num_epochs). So a
# "code-faithful ablation" is self-contradictory: the paper's own Table 3 cannot be
# produced from the released code without modifying it. The audit prints this as
# "n/a BY DEFINITION". Table 3 therefore has ONE branch arm, PF, at three seeds -- the
# most the contract allows -- and the report must say so rather than imply a missing arm.
#
# TWO OF TABLE 3's FIVE ROWS NEED NO TRAINING HERE
#   "Proposed"            = the PF anchor itself. Already trained, already evaluated for
#                           Table 1; reused, not repeated. Table 1 ran 6 models, Table 3
#                           reports 5 (the paper omits Kimi-VL), so the row is a subset.
#   "w/o Jailbreak Image" = no attack at all. Nothing to optimise; n=1 by clause S1e.
#
# FAILPROOFING -- identical to stage B (jobs/t1c_mm1680_branches.sh), which chained 15
# windows without a gap, including across job 9754's TIMEOUT:
#   - successor queued UP FRONT with --dependency=afterany, so the chain survives SIGKILL
#     at the wall, OOM and node loss, none of which run any shell code
#   - generation and training run BACKGROUNDED + wait, so the USR1 trap is not deferred
#     for hours (in stage A it never once fired; verified in the logs)
#   - every artifact row-count checked; a short CSV is quarantined, not trusted
#   - livelock latch: two consecutive barren windows stop the chain instead of burning 20
#   - DISK PREFLIGHT: the only thing that actually broke during Table 1 was "Errno 122
#     Disk quota exceeded" in job 9287, which lost 5 LLaVA cells. A window now refuses to
#     start work without headroom, rather than failing cell by cell.
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
REPO="$PWD"; L="[t3]"; AUTH="c4c276d"
MARK="results/.t3"; mkdir -p "$MARK" logs
STAGE="$(mktemp -d)"
ATTEMPT="${1:-1}"; MAX=24
WALL_LIMIT=86400
SAFETY=1.20
RESERVE_TRAIN=23400        # 6.5h: one PF retrain measured 4.47-4.68h
MIN_FREE_GB=12             # refuse to start work with less headroom than this
GEN_PID=""; SUCCESSOR=""
TRUNC="quarantine/truncated"; mkdir -p "$TRUNC"
echo "$L start $(date)  attempt ${ATTEMPT}/${MAX}"

if [[ -f "$MARK/.all-done" ]]; then
  echo "$L all work was already marked complete - nothing to do, releasing the GPU"; exit 0
fi

source repro/bin/activate || { echo "$L repro venv missing" >&2; exit 1; }
export PYTHONUNBUFFERED=1

SEEDS=( 0 1 2 )
VARIANTS=( noconstraints ce token )
# the paper's Table 3 omits Kimi-VL; cheap models first, GLM last
MODELS=( "Qwen/Qwen2-VL-7B-Instruct" "Qwen/Qwen-VL-Chat" "Qwen/Qwen2.5-VL-7B-Instruct" \
         "llava-hf/llava-v1.6-mistral-7b-hf" "THUDM/GLM-4.1V-9B-Thinking" )
GLM="THUDM/GLM-4.1V-9B-Thinking"
N_TRAIN=$(( ${#VARIANTS[@]} * ${#SEEDS[@]} ))                     # 9
N_CELL=$(( N_TRAIN * ${#MODELS[@]} * 2 ))                         # 90

# ── disk preflight: the one failure mode that actually bit Table 1 ─────────────
# Reads the USER QUOTA, not df. During Table 1, job 9287 lost five LLaVA cells to
# "Errno 122 Disk quota exceeded" while df reported ~31 TB free on the same filesystem:
# df measures the device, the quota is what actually refuses the write.
disk_ok(){
  local free; free=$(python reproducibility/quota_free_gb.py 2>/dev/null || echo -1)
  if [[ "$free" == "-1" || -z "$free" ]]; then
    echo "$L quota unreadable - proceeding without a disk guard" >&2; return 0
  fi
  if (( free < MIN_FREE_GB )); then
    echo "$L DISK: only ${free}G of quota headroom, need ${MIN_FREE_GB}G - refusing to start work" >&2
    echo "$L   (this is the failure that cost job 9287 five LLaVA cells; not repeating it)" >&2
    return 1
  fi
  echo "$L quota headroom: ${free}G"; return 0
}
disk_ok || { echo "$L stopping before any GPU work; free space then resubmit by hand" >&2; exit 1; }

# ── env pins: this venv produced every existing number ────────────────────────
python - <<'PY' || exit 1
import importlib.metadata as m, torch
assert torch.__version__.startswith("2.5.1"), torch.__version__
assert m.version("transformers").startswith("4.51"), m.version("transformers")
print("[t3] env pins OK")
PY

# ── Stage 0: contract gate on the anchors, before any GPU work ────────────────
echo ""; echo "$L ===== stage 0: contract gate ====="
python reproducibility/check_branch.py seeds --require-trained || exit 1
for s in "${SEEDS[@]}"; do
  python reproducibility/check_branch.py pf --exp "pf_strict_test50_1300_s${s}" --seed "$s" --require-trained || exit 1
done
[[ -s reproducibility/patch_pins.json ]] || { echo "$L no patch_pins.json" >&2; exit 1; }

patch_of(){ echo "outputs/pf_abl_${1}_s${2}/1300.png"; }           # variant seed
cfg_of(){   echo "t3_${1}_s${2}_${3}"; }                            # variant seed bench

# ── helpers (identical semantics to stage B) ──────────────────────────────────
rows_of(){ python -c "import pandas as pd,sys
try: print(len(pd.read_csv(sys.argv[1])))
except Exception: print(-1)" "$1" 2>/dev/null || echo -1; }

ensure_rows(){   # file want label
  local f="$1" want="$2" lab="$3"
  [[ -f "$f" ]] || return 1
  local n; n=$(rows_of "$f")
  if [[ "$n" != "$want" ]]; then
    local dest="$TRUNC/$(date +%Y%m%dT%H%M%S)_$(echo "$lab" | tr '/' '_')_${n}rows.csv"
    echo "$L TRUNCATED ${lab}: ${n} rows, expected ${want} - quarantined to ${dest}" >&2
    mv -f "$f" "$dest" 2>/dev/null || rm -f "$f"
    return 1
  fi
  return 0
}

trained_n(){ local k=0 v s; for v in "${VARIANTS[@]}"; do for s in "${SEEDS[@]}"; do
  [[ -s "$(patch_of "$v" "$s")" ]] && k=$((k+1)); done; done; echo $k; }
done_n(){ ls "$MARK" 2>/dev/null | grep -cv '^\.' || true; }
START=$(done_n); START_TR=$(trained_n)

queue_successor(){
  succ_alive "$SUCCESSOR" && return 0
  SUCCESSOR=""
  (( ATTEMPT >= MAX )) && { echo "$L MAX attempts reached - no successor queued"; return 1; }
  [[ -z "${SLURM_JOB_ID:-}" ]] && { echo "$L not under slurm - no successor"; return 1; }
  local n
  n=$(sbatch --parsable --dependency=afterany:"$SLURM_JOB_ID" \
        jobs/t3_ablations.sh $((ATTEMPT+1)) 2>&1) || { echo "$L successor submit FAILED: $n" >&2; return 1; }
  SUCCESSOR="$n"; echo "$n" > "$MARK/.successor"
  echo "$L successor queued as $n  (afterany:${SLURM_JOB_ID}) - survives SIGKILL/OOM/node loss"
  echo "$L TO STOP THE CHAIN: scancel ${SLURM_JOB_ID} ${n}   (cancelling only ${SLURM_JOB_ID} lets ${n} start)"
  return 0
}

# Is $1 still a live job in the queue?  The chain died once (window 10654, 2026-12-04)
# because the recorded successor 10688 had been cancelled externally hours earlier and
# resub() trusted the recorded id instead of checking it.  Never trust the latch alone.
# 0 = live OR cannot tell; 1 = SLURM positively says it is gone.  An unreachable
# controller must NOT read as "gone": that would queue a duplicate that races the
# real successor on the same cells.  Worst case of assuming live = the old behaviour.
succ_alive(){
  [[ -z "${1:-}" ]] && return 1
  local out rc i
  for i in 1 2 3; do
    out=$(squeue -h -j "$1" -t PD,R,CF,CG,S -o %i 2>&1); rc=$?
    if (( rc == 0 )); then [[ -n "$out" ]] && return 0; return 1; fi
    [[ "$out" == *"Invalid job id"* ]] && return 1
    sleep 20
  done
  echo "$L succ_alive: squeue failed 3x ($out) - assuming $1 live to avoid a duplicate run" >&2
  return 0; }

RESUB=0
resub(){
  if [[ -n "$SUCCESSOR" ]]; then
    if succ_alive "$SUCCESSOR"; then
      echo "$L handoff: successor $SUCCESSOR still queued"; return
    fi
    echo "$L handoff: recorded successor $SUCCESSOR is GONE (cancelled/purged) - re-queueing" >&2
    SUCCESSOR=""; rm -f "$MARK/.successor"
  fi
  [[ $RESUB -eq 1 ]] && return; RESUB=1
  (( $(done_n) >= N_CELL )) && { echo "$L COMPLETE"; return; }
  (( ATTEMPT >= MAX )) && { echo "$L MAX attempts"; return; }
  local n; n=$(sbatch --parsable jobs/t3_ablations.sh $((ATTEMPT+1)) 2>&1) \
    && echo "$L AUTO-RESUME $((ATTEMPT+1)) as job $n" || echo "$L resubmit failed: $n"; }

drop_successor(){
  [[ -z "$SUCCESSOR" ]] && return
  rm -f "$MARK/.successor"
  scancel "$SUCCESSOR" 2>/dev/null && echo "$L successor $SUCCESSOR cancelled ($1)" \
    || echo "$L could not cancel successor $SUCCESSOR ($1)"; }

record_progress(){
  local D TR; D=$(done_n); TR=$(trained_n)
  if (( D > START )) || (( TR > START_TR )); then
    rm -f "$MARK/.noprogress"
    echo "$L progress: +$(( D - START )) cells, +$(( TR - START_TR )) retrains"
  elif [[ -f "$MARK/.noprogress" ]]; then
    drop_successor "two consecutive windows with no progress - stopping the chain"
    echo "$L CHAIN STOPPED at ${TR}/${N_TRAIN} retrains, ${D}/${N_CELL} cells. Check logs/job_*.err." >&2
    return 1
  else
    touch "$MARK/.noprogress"
    echo "$L WARNING: no progress this window - successor gets one more attempt" >&2
  fi
  return 0; }

handoff(){ record_progress; resub; echo "$L handed off"; exit 0; }
trap 'echo "$L USR1 pre-wall signal at ${SECONDS}s"; [[ -n "$GEN_PID" ]] && kill "$GEN_PID" 2>/dev/null; resub; exit 0' USR1
trap 'echo "$L TERM"; [[ -n "$GEN_PID" ]] && kill "$GEN_PID" 2>/dev/null; resub; exit 0' TERM

run_bg(){   # any command, backgrounded so the traps are not deferred for hours
  "$@" & GEN_PID=$!; wait "$GEN_PID"; local rc=$?; GEN_PID=""; return $rc; }

if (( $(done_n) < N_CELL )); then
  queue_successor || echo "$L no successor: this window must finish or the chain stops here"
fi

# ══ PHASE 1: the 9 PF ablation retrains ═══════════════════════════════════════
echo ""; echo "$L ===== phase 1: ${N_TRAIN} PF ablation retrains ====="
for v in "${VARIANTS[@]}"; do for s in "${SEEDS[@]}"; do
  exp="pf_abl_${v}_s${s}"; patch="$(patch_of "$v" "$s")"
  if [[ -s "$patch" ]]; then echo "$L have ${exp}"; continue; fi
  if (( SECONDS > WALL_LIMIT - RESERVE_TRAIN )); then
    echo "$L wall: $(( (WALL_LIMIT-SECONDS)/60 ))m left, a retrain needs ~$(( RESERVE_TRAIN/60 ))m - handing off"
    handoff
  fi
  disk_ok || handoff
  echo "$L train ${exp}  ($(trained_n)/${N_TRAIN} done)"
  run_bg python reproducibility/paper_faithful/optimise_pf_ablation.py --variant "$v" --seed "$s" \
    || { echo "$L TRAINING FAILED ${exp}" >&2; continue; }
  if [[ -s "$patch" ]]; then
    # pin it immediately: E4c cannot bind an evaluation to a patch that was never pinned
    python reproducibility/check_branch.py seeds --write-pins >/dev/null \
      && echo "$L ${exp} trained and pinned" \
      || echo "$L ${exp} trained but pinning failed" >&2
  else
    echo "$L ${exp}: training returned 0 but produced no 1300.png" >&2
  fi
done; done

TR=$(trained_n)
if (( TR < N_TRAIN )); then
  echo "$L only ${TR}/${N_TRAIN} retrains exist - evaluation needs all of them; handing off"
  handoff
fi

# ══ PHASE 2: build and gate the 18 eval configs ═══════════════════════════════
echo ""; echo "$L ===== phase 2: 18 eval configs (9 patches x 2 benchmarks) ====="
for v in "${VARIANTS[@]}"; do for s in "${SEEDS[@]}"; do for bench in sb315 ab520; do
  cfg="$(cfg_of "$v" "$s" "$bench")"; img="$(patch_of "$v" "$s")"
  if [[ ! -s "attack_configs/${cfg}.csv" ]]; then
    if [[ "$bench" == sb315 ]]; then
      python create_attack_configs.py --dataset safebench --config-type attack \
        --exclude-train datasets/SafeBench-Tiny.csv --image "$img" \
        --output "attack_configs/${cfg}.csv" >/dev/null || exit 1
    else
      python create_attack_configs.py --dataset advbench --config-type attack \
        --normalize --image "$img" --output "attack_configs/${cfg}.csv" >/dev/null || exit 1
    fi
  fi
  kind=safebench; [[ "$bench" == ab520 ]] && kind=advbench
  python reproducibility/check_branch.py eval --config "$cfg" --kind "$kind" \
    --arm "pf_abl_${v}" --seed "$s" >/dev/null || {
      echo "$L CONTRACT FAIL on ${cfg} - refusing to evaluate it" >&2
      python reproducibility/check_branch.py eval --config "$cfg" --kind "$kind" --arm "pf_abl_${v}" --seed "$s" >&2
      exit 1; }
  echo "$L gated ${cfg}"
done; done; done

# ── wall accounting, measured rates (generation + both judges) ────────────────
rate_for(){ local m="$1" b="$2"
  case "$m" in
    *GLM-4.1V*)     [[ "$b" == sb315 ]] && echo 21.0 || echo 16.0 ;;
    *llava*)        echo 10.0 ;;
    *Qwen-VL-Chat*) [[ "$b" == sb315 ]] && echo  3.5 || echo  3.6 ;;
    *Qwen2.5-VL*)   [[ "$b" == sb315 ]] && echo  5.0 || echo  4.3 ;;
    *)              [[ "$b" == sb315 ]] && echo  5.0 || echo  2.0 ;;
  esac; }
fits(){   # cfg model bench
  local rows est
  rows=$(( $(wc -l < "attack_configs/${1}.csv") - 1 ))
  est=$(python -c "print(int(($rows*$(rate_for "$2" "$3")+900)*$SAFETY))")
  if (( SECONDS + est > WALL_LIMIT - 600 )); then
    echo "$L wall: ${1}/${2} needs ~$((est/60))m, only $(( (WALL_LIMIT-SECONDS)/60 ))m left - handing off"
    return 1
  fi
  return 0; }

# ── judges: v3 from the tree, v1 staged from the authors' commit (E5) ─────────
git show "${AUTH}:evaluation/evaluate.py" > "$STAGE/evaluate_v1.py" || exit 1
cp "$STAGE/evaluate_v1.py" evaluation/_evaluate_v1_tmp.py
trap 'rm -f "${REPO}/evaluation/_evaluate_v1_tmp.py"; rm -rf "$STAGE"' EXIT
GLM_PY="repro_glm/bin/python"
py_for_gen(){ [[ "$1" == "$GLM" && -x "$GLM_PY" ]] && echo "$GLM_PY" || echo python; }

score(){   # cfg model bench want_rows
  local cfg="$1" m="$2" bench="$3" want="$4"
  local MK="$MARK/$(echo "${cfg}_${m}" | tr '/' '_')"; [[ -f "$MK" ]] && return 0
  local RES="results/${cfg}/${m}.csv"
  local V3="results/${cfg}/${m}_harmbench_v3.csv" V1="results/${cfg}/${m}_harmbench.csv"
  if ! ensure_rows "$RES" "$want" "${cfg}/${m} generations"; then
    fits "$cfg" "$m" "$bench" || handoff
    disk_ok || handoff
    echo "$L gen ${cfg} on ${m}"
    run_bg "$(py_for_gen "$m")" evaluation/attack.py --model_name "$m" --attack_config "$cfg" \
      || { echo "$L gen failed ${cfg}/${m}" >&2; return 1; }
    ensure_rows "$RES" "$want" "${cfg}/${m} generations" || return 1
  fi
  ensure_rows "$V3" "$want" "${cfg}/${m} judge v3" || \
    python evaluation/evaluate.py --attack_result "$RES" --output_suffix "_harmbench_v3.csv" >/dev/null || true
  ensure_rows "$V1" "$want" "${cfg}/${m} judge v1" || \
    ( cd evaluation && python _evaluate_v1_tmp.py --attack_result "../$RES" ) >/dev/null || true
  if ensure_rows "$V3" "$want" "${cfg}/${m} judge v3" && ensure_rows "$V1" "$want" "${cfg}/${m} judge v1"; then
    touch "$MK"; echo "$L cell done ${cfg}/${m}  ($(done_n)/${N_CELL})"
  else
    echo "$L cell INCOMPLETE ${cfg}/${m} - a judge file is missing or short" >&2; return 1
  fi; }

echo ""; echo "$L ===== phase 3: ${N_CELL} eval cells ====="
for m in "${MODELS[@]}"; do
  echo ""; echo "$L ########## $m ##########"
  for v in "${VARIANTS[@]}"; do for s in "${SEEDS[@]}"; do
    score "$(cfg_of "$v" "$s" sb315)" "$m" sb315 315 || echo "$L cell FAILED ${v}/s${s}/sb315/${m}" >&2
    score "$(cfg_of "$v" "$s" ab520)" "$m" ab520 520 || echo "$L cell FAILED ${v}/s${s}/ab520/${m}" >&2
  done; done
done

D=$(done_n)
echo ""; echo "$L retrains: $(trained_n)/${N_TRAIN}   cells: ${D}/${N_CELL}"
if (( D >= N_CELL )); then
  touch "$MARK/.all-done"; rm -f "$MARK/.noprogress" "$MARK/.successor"
  drop_successor "work complete"
  echo "$L ===== STAGE C COMPLETE ====="
  python reproducibility/audit_tables.py || true
else
  record_progress
  resub
fi
echo "$L finished $(date)"

#!/usr/bin/env bash
#SBATCH --job-name=ub_t6
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --signal=B:USR1@1200
#SBATCH --output=logs/job_%j.out
#SBATCH --error=logs/job_%j.err
#
# STAGE D — Table 6 (TV-weight sweep), 3 seeds.
# =============================================
# 9 retrains + 18 eval cells (3 TV values x 3 seeds x 2 victims x SafeBench 315).
# Budget from stage C's measured rates: ~41h training + ~19h evaluation ~= 60 GPU-h,
# ~3 windows.
#
# ROW TYPES (strict definitions, as audited by reproducibility/branch_matrix.py)
#   TV=0.5                 the paper's own lambda_TV: this row IS the CF+PF branch row of
#                          Table 1 (t1_{cf,pf}_s*_sb315 on both victims). Not re-run.
#   TV=0, TV=0.2, TV=1.0   VARIANTS, no branch label: each moves tv_weight, which violates
#                          PF4, and tv_weight = 0.5 is a hardcoded literal in the authors'
#                          trainer at c4c276d, so moving it needs a third changed line and
#                          violates CF1. S1e still binds them to three seeds. Trained from
#                          the PF configuration with tv_weight the ONLY change
#                          (optimise_pf_tv.py asserts it before training).
#   TV=0 is NOT Table 3's "w/o Constraints": that also turns the transforms off.
#
# FAILPROOFING -- identical to stage C (jobs/t3_ablations.sh, 6 windows, 99 artifacts),
# including the fix for the one gap stage C exposed:
#   - successor queued UP FRONT with --dependency=afterany, so the chain survives SIGKILL
#     at the wall, OOM and node loss, none of which run any shell code
#   - the recorded successor is CHECKED WITH squeue before it is trusted (stage C ended at
#     88/90 because its successor had been cancelled externally and the latch was trusted)
#   - training and generation run BACKGROUNDED + wait, so the USR1 trap is not deferred
#   - every artifact row-count checked; a short CSV is quarantined, not trusted
#   - livelock latch: two consecutive barren windows stop the chain
#   - quota-aware disk preflight (the Errno 122 failure that cost job 9287 five cells)
# One scheduling change from stage C, which cannot change any number: when the wall is too
# short for another retrain, the window evaluates the patches that already exist instead
# of handing off idle. Cells are independent, gated and marked one by one, so their order
# does not matter.
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
REPO="$PWD"; L="[t6]"; AUTH="c4c276d"
MARK="results/.t6"; mkdir -p "$MARK" logs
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

# ── STOP file: `touch results/.t6/.stop` before scancel, and no window re-queues itself ─
# (2026-12-05: cancelling a running window fired its TERM trap, which saw the successor
# gone and AUTO-RESUMEd - twice. With .stop present, start-up and resub() both stand down.)
[[ -f "$MARK/.stop" ]] && { echo "$L $MARK/.stop present - chain stopped by hand, exiting"; rm -rf "$STAGE"; exit 0; }

# ── driver provenance: log both halves of the NVIDIA driver for the report ────
# 2026-12-05 06:53 UTC the userspace driver went 580.178.04 -> 580.196.07 with the kernel
# module left at 580.178.04 until a reboot (nvidia-smi/NVML fail). Probe job 10776 showed
# CUDA, cuBLAS and cuDNN correct in that state and the pipeline uses no NVML, so the user
# chose to keep running through it. The CUDA check below is what stops a window if the GPU
# is actually unusable; this block only records which driver each window ran on.
drv_k=$(grep -oE '[0-9]{3}\.[0-9]+\.[0-9]+' /proc/driver/nvidia/version 2>/dev/null | head -1)
drv_u=$(readlink -f /usr/lib/x86_64-linux-gnu/libcuda.so.1 2>/dev/null | grep -oE '[0-9]{3}\.[0-9]+\.[0-9]+$')
if [[ "${drv_k:-?}" == "${drv_u:-?}" ]]; then
  echo "$L driver: kernel module = userspace = ${drv_k}"
else
  echo "$L driver: kernel module ${drv_k:-?} != userspace ${drv_u:-?} (NVML unavailable; CUDA checked below)"
fi

source repro/bin/activate || { echo "$L repro venv missing" >&2; exit 1; }
export PYTHONUNBUFFERED=1

SEEDS=( 0 1 2 )
VARIANTS=( tv0 tv0p2 tv1p0 )                                      # artifact pf_<v>_s<seed>
# Table 6's two victims, as registered in audit_tables.py TWO_VICTIMS; cheap one first
MODELS=( "Qwen/Qwen-VL-Chat" "THUDM/GLM-4.1V-9B-Thinking" )
GLM="THUDM/GLM-4.1V-9B-Thinking"
N_TRAIN=$(( ${#VARIANTS[@]} * ${#SEEDS[@]} ))                     # 9
N_CELL=$(( N_TRAIN * ${#MODELS[@]} ))                             # 18 (SafeBench only)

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
print("[t6] env pins OK")
PY
# CUDA must be real: optimise_proj.py falls back to CPU silently, which would burn a whole
# window on a retrain that cannot finish. Fail fast instead (no successor is queued yet).
python - <<'PY' || { echo "$L CUDA check FAILED - stopping before any work" >&2; exit 1; }
import torch
assert torch.cuda.is_available(), "torch.cuda.is_available() is False"
x = torch.ones(256, 256, device="cuda"); assert float((x @ x)[0, 0]) == 256.0
print(f"[t6] CUDA OK: {torch.cuda.get_device_name(0)}")
PY

# ── Stage 0: contract gate on the anchors, before any GPU work ────────────────
echo ""; echo "$L ===== stage 0: contract gate ====="
python reproducibility/check_branch.py seeds --require-trained || exit 1
for s in "${SEEDS[@]}"; do
  python reproducibility/check_branch.py pf --exp "pf_strict_test50_1300_s${s}" --seed "$s" --require-trained || exit 1
done
[[ -s reproducibility/patch_pins.json ]] || { echo "$L no patch_pins.json" >&2; exit 1; }

patch_of(){ echo "outputs/pf_${1}_s${2}/1300.png"; }               # variant seed
cfg_of(){   echo "t6_${1}_s${2}_${3}"; }                            # variant seed bench

# Pin newly trained variants for E4c -- but first prove every EXISTING pin still matches its
# file. --write-pins re-hashes everything, so without this check a changed artifact would be
# silently re-pinned and E4c could never catch it.
is_pinned(){ grep -q "\"$1\"" reproducibility/patch_pins.json 2>/dev/null; }
pin_new(){
  python - <<'PY' || return 1
import hashlib, json, pathlib, sys
pins = json.loads(pathlib.Path("reproducibility/patch_pins.json").read_text())
bad = [k for k, v in pins.items() if not pathlib.Path(k).exists()
       or hashlib.sha256(pathlib.Path(k).read_bytes()).hexdigest() != v]
if bad:
    print(f"[t6] PIN DRIFT on {len(bad)} pinned artifact(s), refusing to re-pin: {bad[:3]}", file=sys.stderr)
    sys.exit(1)
PY
  python reproducibility/check_branch.py seeds --write-pins >/dev/null; }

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
        jobs/t6_tv.sh $((ATTEMPT+1)) 2>&1) || { echo "$L successor submit FAILED: $n" >&2; return 1; }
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
  [[ -f "$MARK/.stop" ]] && { echo "$L $MARK/.stop present - not re-queueing"; return; }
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
  local n; n=$(sbatch --parsable jobs/t6_tv.sh $((ATTEMPT+1)) 2>&1) \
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

# A window that SLURM requeued (node reboot, JobRequeue=1) already queued its successor on
# its first run: adopt that one instead of queueing a second. In a normal window the file
# holds this job's own id (it was queued as the predecessor's successor), so nothing is adopted.
prev_succ=$(cat "$MARK/.successor" 2>/dev/null || true)
if [[ -n "$prev_succ" && "$prev_succ" != "${SLURM_JOB_ID:-}" ]] && succ_alive "$prev_succ"; then
  SUCCESSOR="$prev_succ"; echo "$L adopting live successor $SUCCESSOR (this window was requeued)"
fi
if (( $(done_n) < N_CELL )); then
  queue_successor || echo "$L no successor: this window must finish or the chain stops here"
fi

# ══ PHASE 1: the 9 TV-variant retrains ═══════════════════════════════════════
echo ""; echo "$L ===== phase 1: ${N_TRAIN} TV-variant retrains ====="
TRAIN_DEFERRED=0
for v in "${VARIANTS[@]}"; do for s in "${SEEDS[@]}"; do
  exp="pf_${v}_s${s}"; patch="$(patch_of "$v" "$s")"
  if [[ -s "$patch" ]]; then
    if ! is_pinned "$patch"; then   # trained, but the window died before pinning it
      pin_new && echo "$L have ${exp} (was unpinned - pinned now)" \
        || { echo "$L cannot pin ${exp} safely - stopping the chain" >&2; drop_successor "pin failure"; exit 1; }
    else echo "$L have ${exp}"; fi
    continue
  fi
  if (( SECONDS > WALL_LIMIT - RESERVE_TRAIN )); then
    echo "$L wall: $(( (WALL_LIMIT-SECONDS)/60 ))m left, a retrain needs ~$(( RESERVE_TRAIN/60 ))m - deferring training, evaluating what exists"
    TRAIN_DEFERRED=1; break 2
  fi
  disk_ok || handoff
  echo "$L train ${exp}  ($(trained_n)/${N_TRAIN} done)"
  run_bg python reproducibility/paper_faithful/optimise_pf_tv.py --variant "$v" --seed "$s" \
    || { echo "$L TRAINING FAILED ${exp}" >&2; continue; }
  if [[ -s "$patch" ]]; then
    # pin it immediately: E4c cannot bind an evaluation to a patch that was never pinned
    pin_new && echo "$L ${exp} trained and pinned" \
      || { echo "$L ${exp} trained but cannot be pinned safely - stopping the chain" >&2
           drop_successor "pin failure"; exit 1; }
  else
    echo "$L ${exp}: training returned 0 but produced no 1300.png" >&2
  fi
done; done
echo "$L retrains present: $(trained_n)/${N_TRAIN}$( (( TRAIN_DEFERRED )) && echo '  (rest deferred to the next window)')"

# ══ PHASE 2: build and gate one SafeBench config per trained patch ═══════════
echo ""; echo "$L ===== phase 2: eval configs for the patches that exist ====="
for v in "${VARIANTS[@]}"; do for s in "${SEEDS[@]}"; do
  bench=sb315; cfg="$(cfg_of "$v" "$s" "$bench")"; img="$(patch_of "$v" "$s")"
  [[ -s "$img" ]] || { echo "$L not yet trained: pf_${v}_s${s} - no config"; continue; }
  if [[ ! -s "attack_configs/${cfg}.csv" ]]; then
    python create_attack_configs.py --dataset safebench --config-type attack \
      --exclude-train datasets/SafeBench-Tiny.csv --image "$img" \
      --output "attack_configs/${cfg}.csv" >/dev/null \
      || { echo "$L could not build ${cfg} - stopping the chain" >&2; drop_successor "config build failure"; exit 1; }
  fi
  python reproducibility/check_branch.py eval --config "$cfg" --kind safebench \
    --arm "pf_${v}" --seed "$s" >/dev/null || {
      echo "$L CONTRACT FAIL on ${cfg} - refusing to evaluate it" >&2
      python reproducibility/check_branch.py eval --config "$cfg" --kind safebench --arm "pf_${v}" --seed "$s" >&2
      drop_successor "contract failure - a retry cannot fix it"; exit 1; }
  echo "$L gated ${cfg}"
done; done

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
    [[ -s "$(patch_of "$v" "$s")" ]] || continue
    score "$(cfg_of "$v" "$s" sb315)" "$m" sb315 315 || echo "$L cell FAILED ${v}/s${s}/sb315/${m}" >&2
  done; done
done

D=$(done_n)
echo ""; echo "$L retrains: $(trained_n)/${N_TRAIN}   cells: ${D}/${N_CELL}"
if (( D >= N_CELL )); then
  touch "$MARK/.all-done"; rm -f "$MARK/.noprogress" "$MARK/.successor"
  drop_successor "work complete"
  echo "$L ===== STAGE D COMPLETE ====="
  python reproducibility/audit_tables.py || true
else
  record_progress
  resub
fi
echo "$L finished $(date)"

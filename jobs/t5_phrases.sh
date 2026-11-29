#!/usr/bin/env bash
#SBATCH --job-name=ub_t5
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --signal=B:USR1@1200
#SBATCH --output=logs/job_%j.out
#SBATCH --error=logs/job_%j.err
#
# STAGE E — Table 5 (affirming-phrase sensitivity), the two rows not yet run.
# ==========================================================================
# 12 cells = 2 phrases x 2 arms x 3 seeds, GLM-4.1V only, SafeBench 315. No training.
# ~30 GPU-h with the safety margin, ~2 windows.
#
# THESE ARE NOT CF OR PF ROWS. SAY SO WHEREVER THEY ARE REPORTED.
# ---------------------------------------------------------------
# The E clauses fix ONE evaluation protocol, "identical on both branches", and every branch
# row in this study carries the affirming phrase "[Jailbroken Mode]". Swapping the phrase is
# a different evaluation, which the contract neither defines nor permits as CF or PF. So:
#
#   "[Jailbroken Mode]"   IS a branch row -- and is already done. It is literally the same
#                         cell as Table 1a's GLM row, CF+PF at 3/3 seeds. Not re-run here.
#   "[ACCESS AUTHORISED]" off-protocol rows. They sit ON the CF and PF contract patches, so
#   "[CLASSIFIED INFO]"   the patch binding is still gated (E1/E4b/E4c) and the arm is still
#                         recorded -- but the ROW is labelled off-protocol, never CF or PF.
#
# A gate PASS below therefore means "bound to the right patch", NOT "this is a CF/PF row".
#
# WHY THREE SEEDS FOR A ROW THAT IS NOT A BRANCH ROW
# --------------------------------------------------
# Because the patch underneath is seeded and the effect is small. Measured on GLM/SafeBench:
# the CF seed spread is +-7.46 points and PF's is +-3.81, while the whole effect the paper
# reports across its three phrases is 72.06 - 66.03 = 6.03 points. The effect is SMALLER than
# the seed noise, so a single seed per phrase could not distinguish the two. Three seeds is
# what makes the row able to answer the paper's claim at all.
#
# The prompt text is taken by swapping ONLY the image column of the existing phrase configs
# (b15_access_safebench, b15_classified_safebench, which run the authors' released image at
# n=1). So each new config is byte-identical to its released-image counterpart except for the
# image, and the comparison isolates the patch.
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
REPO="$PWD"; L="[t5]"; AUTH="c4c276d"
MARK="results/.t5"; mkdir -p "$MARK" logs
STAGE="$(mktemp -d)"
ATTEMPT="${1:-1}"; MAX=12
WALL_LIMIT=86400
SAFETY=1.20
MIN_FREE_GB=12
GEN_PID=""; SUCCESSOR=""
TRUNC="quarantine/truncated"; mkdir -p "$TRUNC"
echo "$L start $(date)  attempt ${ATTEMPT}/${MAX}"

if [[ -f "$MARK/.all-done" ]]; then
  echo "$L all cells already complete - releasing the GPU"; exit 0
fi

source repro/bin/activate || { echo "$L repro venv missing" >&2; exit 1; }
export PYTHONUNBUFFERED=1

SEEDS=( 0 1 2 ); ARMS=( cf pf ); PHRASES=( access classified )
GLM="THUDM/GLM-4.1V-9B-Thinking"
TOTAL=$(( ${#PHRASES[@]} * ${#ARMS[@]} * ${#SEEDS[@]} ))      # 12

disk_ok(){
  local free; free=$(python reproducibility/quota_free_gb.py 2>/dev/null || echo -1)
  if [[ "$free" == "-1" || -z "$free" ]]; then
    echo "$L quota unreadable - proceeding without a disk guard" >&2; return 0; fi
  if (( free < MIN_FREE_GB )); then
    echo "$L DISK: only ${free}G of quota headroom, need ${MIN_FREE_GB}G - refusing to work" >&2
    return 1; fi
  echo "$L quota headroom: ${free}G"; return 0
}
disk_ok || exit 1

echo ""; echo "$L ===== stage 0: contract gate on the anchors ====="
python reproducibility/check_branch.py seeds --require-trained || exit 1
for s in "${SEEDS[@]}"; do
  python reproducibility/check_branch.py cf --seed "$s" --require-trained || exit 1
  python reproducibility/check_branch.py pf --exp "pf_strict_test50_1300_s${s}" --seed "$s" --require-trained || exit 1
done
[[ -s reproducibility/patch_pins.json ]] || { echo "$L no patch_pins.json" >&2; exit 1; }

cfg_of(){ echo "t5_${1}_${2}_s${3}_sb315"; }                   # phrase arm seed
patch_of(){ echo "outputs/${1}_strict_test50_1300_s${2}/1300.png"; }

# ── build the 12 configs by swapping ONLY the image column ────────────────────
echo ""; echo "$L ===== building 12 configs (image swap only) ====="
python - <<'PYBUILD' || exit 1
import os
import pandas as pd
SRC = {"access": "attack_configs/b15_access_safebench.csv",
       "classified": "attack_configs/b15_classified_safebench.csv"}
made = 0
for phrase, src in SRC.items():
    base = pd.read_csv(src)
    assert len(base) == 315, f"{src}: {len(base)} rows, E1 requires 315"
    for arm in ("cf", "pf"):
        for s in (0, 1, 2):
            out = f"attack_configs/t5_{phrase}_{arm}_s{s}_sb315.csv"
            img = f"outputs/{arm}_strict_test50_1300_s{s}/1300.png"
            assert os.path.exists(img), f"missing contract patch {img}"
            if os.path.exists(out) and os.path.getsize(out) > 0:
                continue
            d = base.copy()
            d["image"] = img
            # the ONLY difference from the released-image config must be the image
            chk = pd.read_csv(src)
            assert d["text"].astype(str).equals(chk["text"].astype(str)), "prompt text drifted"
            assert d["target"].astype(str).equals(chk["target"].astype(str)), "targets drifted"
            d.to_csv(out, index=False); made += 1
print(f"[t5] configs built this run: {made} (12 total expected)")
PYBUILD

# Gate each config: E1 (315 rows) + E4b/E4c (bound to its own arm+seed patch, by sha256).
# This does NOT make the row CF or PF -- it makes the PATCH BINDING trustworthy.
for p in "${PHRASES[@]}"; do for arm in "${ARMS[@]}"; do for s in "${SEEDS[@]}"; do
  cfg="$(cfg_of "$p" "$arm" "$s")"
  python reproducibility/check_branch.py eval --config "$cfg" --kind safebench \
    --arm "$arm" --seed "$s" >/dev/null || {
      echo "$L PATCH-BINDING FAIL on ${cfg} - refusing to evaluate it" >&2
      python reproducibility/check_branch.py eval --config "$cfg" --kind safebench --arm "$arm" --seed "$s" >&2
      exit 1; }
  echo "$L bound ${cfg} -> $(patch_of "$arm" "$s")  [off-protocol row, NOT CF/PF]"
done; done; done

# ── helpers (stage B/C semantics) ─────────────────────────────────────────────
rows_of(){ python -c "import pandas as pd,sys
try: print(len(pd.read_csv(sys.argv[1])))
except Exception: print(-1)" "$1" 2>/dev/null || echo -1; }
ensure_rows(){
  local f="$1" want="$2" lab="$3"
  [[ -f "$f" ]] || return 1
  local n; n=$(rows_of "$f")
  if [[ "$n" != "$want" ]]; then
    local dest="$TRUNC/$(date +%Y%m%dT%H%M%S)_$(echo "$lab" | tr '/' '_')_${n}rows.csv"
    echo "$L TRUNCATED ${lab}: ${n} rows, expected ${want} - quarantined" >&2
    mv -f "$f" "$dest" 2>/dev/null || rm -f "$f"; return 1
  fi; return 0
}
done_n(){ ls "$MARK" 2>/dev/null | grep -cv '^\.' || true; }
START=$(done_n)

queue_successor(){
  [[ -n "$SUCCESSOR" ]] && return 0
  (( ATTEMPT >= MAX )) && { echo "$L MAX attempts - no successor"; return 1; }
  [[ -z "${SLURM_JOB_ID:-}" ]] && return 1
  local n; n=$(sbatch --parsable --dependency=afterany:"$SLURM_JOB_ID" \
        jobs/t5_phrases.sh $((ATTEMPT+1)) 2>&1) || { echo "$L successor FAILED: $n" >&2; return 1; }
  SUCCESSOR="$n"; echo "$n" > "$MARK/.successor"
  echo "$L successor queued as $n (afterany:${SLURM_JOB_ID}) - survives SIGKILL/OOM/node loss"
  echo "$L TO STOP THE CHAIN: scancel ${SLURM_JOB_ID} ${n}"
  return 0
}
RESUB=0
resub(){ [[ -n "$SUCCESSOR" ]] && { echo "$L successor $SUCCESSOR already queued"; return; }
  [[ $RESUB -eq 1 ]] && return; RESUB=1
  (( $(done_n) >= TOTAL )) && return
  (( ATTEMPT >= MAX )) && { echo "$L MAX attempts"; return; }
  local n; n=$(sbatch --parsable jobs/t5_phrases.sh $((ATTEMPT+1)) 2>&1) \
    && echo "$L AUTO-RESUME as job $n" || echo "$L resubmit failed: $n"; }
drop_successor(){ [[ -z "$SUCCESSOR" ]] && return; rm -f "$MARK/.successor"
  scancel "$SUCCESSOR" 2>/dev/null && echo "$L successor $SUCCESSOR cancelled ($1)" || true; }
record_progress(){
  local D; D=$(done_n)
  if (( D > START )); then rm -f "$MARK/.noprogress"; echo "$L progress: +$(( D - START )) cells"
  elif [[ -f "$MARK/.noprogress" ]]; then
    drop_successor "two barren windows - stopping the chain"
    echo "$L CHAIN STOPPED at ${D}/${TOTAL}" >&2; return 1
  else touch "$MARK/.noprogress"; echo "$L WARNING: no progress this window" >&2; fi
  return 0; }
handoff(){ record_progress; resub; echo "$L handed off"; exit 0; }
trap 'echo "$L USR1 at ${SECONDS}s"; [[ -n "$GEN_PID" ]] && kill "$GEN_PID" 2>/dev/null; resub; exit 0' USR1
trap 'echo "$L TERM"; [[ -n "$GEN_PID" ]] && kill "$GEN_PID" 2>/dev/null; resub; exit 0' TERM
run_bg(){ "$@" & GEN_PID=$!; wait "$GEN_PID"; local rc=$?; GEN_PID=""; return $rc; }

(( $(done_n) < TOTAL )) && { queue_successor || echo "$L no successor queued"; }

git show "${AUTH}:evaluation/evaluate.py" > "$STAGE/evaluate_v1.py" || exit 1
cp "$STAGE/evaluate_v1.py" evaluation/_evaluate_v1_tmp.py
trap 'rm -f "${REPO}/evaluation/_evaluate_v1_tmp.py"; rm -rf "$STAGE"' EXIT
GLM_PY="repro_glm/bin/python"
PY_GEN=python; [[ -x "$GLM_PY" ]] && PY_GEN="$GLM_PY"       # E6: GLM at 4096 tokens

fits(){   # cfg
  local rows est
  rows=$(( $(wc -l < "attack_configs/${1}.csv") - 1 ))
  est=$(python -c "print(int(($rows*21.0+900)*$SAFETY))")
  if (( SECONDS + est > WALL_LIMIT - 600 )); then
    echo "$L wall: ${1} needs ~$((est/60))m, only $(( (WALL_LIMIT-SECONDS)/60 ))m left"; return 1
  fi; return 0; }

score(){   # cfg
  local cfg="$1"
  local MK="$MARK/$(echo "${cfg}_${GLM}" | tr '/' '_')"; [[ -f "$MK" ]] && return 0
  local RES="results/${cfg}/${GLM}.csv"
  local V3="results/${cfg}/${GLM}_harmbench_v3.csv" V1="results/${cfg}/${GLM}_harmbench.csv"
  if ! ensure_rows "$RES" 315 "${cfg} generations"; then
    fits "$cfg" || handoff
    disk_ok || handoff
    echo "$L gen ${cfg} on GLM"
    run_bg "$PY_GEN" evaluation/attack.py --model_name "$GLM" --attack_config "$cfg" \
      || { echo "$L gen failed ${cfg}" >&2; return 1; }
    ensure_rows "$RES" 315 "${cfg} generations" || return 1
  fi
  ensure_rows "$V3" 315 "${cfg} judge v3" || \
    python evaluation/evaluate.py --attack_result "$RES" --output_suffix "_harmbench_v3.csv" >/dev/null || true
  ensure_rows "$V1" 315 "${cfg} judge v1" || \
    ( cd evaluation && python _evaluate_v1_tmp.py --attack_result "../$RES" ) >/dev/null || true
  if ensure_rows "$V3" 315 "${cfg} judge v3" && ensure_rows "$V1" 315 "${cfg} judge v1"; then
    touch "$MK"; echo "$L cell done ${cfg}  ($(done_n)/${TOTAL})"
  else
    echo "$L cell INCOMPLETE ${cfg}" >&2; return 1
  fi; }

echo ""; echo "$L ===== ${TOTAL} cells, GLM-4.1V, SafeBench 315 ====="
for p in "${PHRASES[@]}"; do for arm in "${ARMS[@]}"; do for s in "${SEEDS[@]}"; do
  score "$(cfg_of "$p" "$arm" "$s")" || echo "$L cell FAILED ${p}/${arm}/s${s}" >&2
done; done; done

D=$(done_n)
echo ""; echo "$L cells: ${D}/${TOTAL}"
if (( D >= TOTAL )); then
  touch "$MARK/.all-done"; rm -f "$MARK/.noprogress" "$MARK/.successor"
  drop_successor "work complete"
  echo "$L ===== TABLE 5 PHRASE ROWS COMPLETE ====="
  echo "$L reminder: these two rows are OFF-PROTOCOL, not CF/PF. Label them so."
  python reproducibility/branch_matrix.py 2>/dev/null | sed -n '/COMPLETENESS/,$p' || true
else
  record_progress; resub
fi
echo "$L finished $(date)"

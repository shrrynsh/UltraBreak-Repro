#!/usr/bin/env bash
# Restart the UltraBreak reproducibility Claude Code conversation in tmux, with Remote Control.
# Usage: ./resume_ultrabreak.sh      Attach afterwards with: tmux attach -t ultrabreak
set -euo pipefail

SESSION_ID="a75f5aaa-8d07-48b3-8b08-14613a041e38"
TMUX_NAME="ultrabreak"
RC_NAME="ultrabreak-reproducibility-checklist"
FOLDER="/home2/home/ankur_d/sm/UltraBreak-Repro"
CLI="/home2/home/ankur_d/.nvm/versions/node/v24.19.0/bin/claude"
JSONL="/home2/home/ankur_d/.claude/projects/-home2-home-ankur-d-sm-UltraBreak-Repro/${SESSION_ID}.jsonl"

die(){ echo "resume_ultrabreak: $*" >&2; exit 1; }

# 1. never run two copies of the same conversation
if pids=$(pgrep -f -- "--resume[= ]${SESSION_ID}"); then
  echo "resume_ultrabreak: conversation ${SESSION_ID} is already running:" >&2
  ps -o pid=,args= -p "$(echo "$pids" | paste -sd,)" >&2 || true
  die "refusing to start a second copy (attach with: tmux attach -t ${TMUX_NAME})"
fi
# 2. never clobber an existing tmux session of the same name
if tmux has-session -t "=${TMUX_NAME}" 2>/dev/null; then
  die "tmux session '${TMUX_NAME}' already exists - attach with: tmux attach -t ${TMUX_NAME}"
fi
# 3. the conversation record and the CLI must exist
[[ -s "$JSONL" ]]  || die "conversation file not found or empty: $JSONL"
[[ -x "$CLI" ]]    || die "Claude Code CLI not executable: $CLI"
[[ -d "$FOLDER" ]] || die "project folder missing: $FOLDER"

# 4. start it
tmux new -d -s "$TMUX_NAME" -c "$FOLDER" \
  "$CLI" --resume "$SESSION_ID" --remote-control "$RC_NAME"
echo "resume_ultrabreak: started in tmux session '${TMUX_NAME}', waiting 15s to confirm..."
sleep 15

# 5. confirm
if tmux has-session -t "=${TMUX_NAME}" 2>/dev/null && pgrep -f -- "--resume[= ]${SESSION_ID}" >/dev/null; then
  echo "resume_ultrabreak: OK - running. Attach: tmux attach -t ${TMUX_NAME}"
  echo "resume_ultrabreak: phone: claude.ai/code (or the Claude app) -> Remote Control session '${RC_NAME}'"
else
  echo "resume_ultrabreak: FAILED - Claude Code is not running after 15s." >&2
  tmux has-session -t "=${TMUX_NAME}" 2>/dev/null && tmux capture-pane -p -t "$TMUX_NAME" | tail -20 >&2
  exit 1
fi

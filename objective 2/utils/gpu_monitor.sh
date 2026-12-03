#!/usr/bin/env bash
# gpu_monitor.sh -- logs one line a minute about GPU memory while training runs.
#
#   bash utils/gpu_monitor.sh                  every 60 s: append one line to logs/gpu_monitor.log
#   bash utils/gpu_monitor.sh --once           print the line once, write nothing
#   bash utils/gpu_monitor.sh --interval 30    a different period in seconds
#   bash utils/gpu_monitor.sh --count 5        stop after 5 lines (0 = until killed)
#   bash utils/gpu_monitor.sh --log PATH       a different log file
#
# The line:   <UTC time> | <MIG memory> | train: alive|none | <last epoch line>
# Environment: NVIDIA_SMI, MIG_MEM_PATTERN, NVIDIA_SMI_TIMEOUT (seconds).
set -u

INTERVAL=60
COUNT=0
ONCE=0
LOG="logs/gpu_monitor.log"
NVIDIA_SMI="${NVIDIA_SMI:-nvidia-smi}"
NVIDIA_SMI_TIMEOUT="${NVIDIA_SMI_TIMEOUT:-20}"
MIG_MEM_PATTERN="${MIG_MEM_PATTERN:-MiB / 40320MiB}"

while [ $# -gt 0 ]; do
  case "$1" in
    --once) ONCE=1 ;;
    --interval) INTERVAL="$2"; shift ;;
    --count) COUNT="$2"; shift ;;
    --log) LOG="$2"; shift ;;
    -h|--help) grep '^#' "$0" | tail -n +2 | cut -c3-; exit 0 ;;
    *) echo "gpu_monitor.sh: unknown option '$1'" >&2; exit 2 ;;
  esac
  shift
done

mig_memory() {
  if ! command -v "$NVIDIA_SMI" >/dev/null 2>&1; then
    echo "nvidia-smi: n/a"
    return
  fi
  local out status field
  # use a timeout since nvidia-smi can hang; `local` is separate so $? is
  # the command's status
  if command -v timeout >/dev/null 2>&1; then
    out="$(timeout "$NVIDIA_SMI_TIMEOUT" "$NVIDIA_SMI" 2>/dev/null)"
    status=$?
  else
    out="$("$NVIDIA_SMI" 2>/dev/null)"
    status=$?
  fi
  if [ "$status" -eq 124 ]; then
    echo "mig: timeout"
    return
  fi
  field="$(printf '%s\n' "$out" | grep -F -m1 -- "$MIG_MEM_PATTERN" \
           | grep -o -E '[0-9]+MiB / [0-9]+MiB' | tail -n 1)"
  if [ -n "$field" ]; then
    echo "$field"
  else
    echo "mig: n/a"
  fi
}

train_alive() {
  # ps -eo args lists full command lines; ps -ef is the fallback
  if ( ps -eo args 2>/dev/null || ps -ef 2>/dev/null ) | grep -v grep | grep -Fq 'python -u main.py'; then
    echo "train: alive"
  else
    echo "train: none"
  fi
}

last_epoch() {
  local f line
  f="$(ls -t logs/o2_train_*.log 2>/dev/null | head -n 1)"
  if [ -z "$f" ]; then
    echo "epoch: n/a"
    return
  fi
  line="$(tr '\r' '\n' < "$f" | grep -E 'Epoch [0-9]+/[0-9]+ ' | tail -n 1)"
  line="${line#"${line%%[![:space:]]*}"}"       # strip the leading indent
  if [ -n "$line" ]; then
    echo "$line"
  else
    echo "epoch: n/a ($f)"
  fi
}

one_line() {
  printf '%s | %s | %s | %s\n' "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" \
         "$(mig_memory)" "$(train_alive)" "$(last_epoch)"
}

if [ "$ONCE" = 1 ]; then
  one_line
  exit 0
fi

mkdir -p "$(dirname "$LOG")"
n=0
while :; do
  one_line | tee -a "$LOG"
  n=$((n + 1))
  if [ "$COUNT" -gt 0 ] && [ "$n" -ge "$COUNT" ]; then
    break
  fi
  sleep "$INTERVAL"
done

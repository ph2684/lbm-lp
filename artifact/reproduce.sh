#!/bin/sh
# Run the artifact on a Linux host (the drivers fork their workers).  Each step can be one job of a queue; see
# artifact/README.md.
#   sh artifact/reproduce.sh setup  DIR REPO COMMIT     clone REPO at COMMIT into DIR and build the locked environment
#   sh artifact/reproduce.sh group  DIR GROUP [LIMIT]   rerun one manifest group, then compare its records (LIMIT: smoke test)
#   sh artifact/reproduce.sh final  DIR                 design-input and literal checks, regeneration, summary
# Settings (environment variables):
#   JOBS      workers per group (default 6)
#   JOBS_LOW  workers when the 1-minute load average exceeds LOAD_MAX at the start of a step (default 4)
#   LOAD_MAX  load threshold for JOBS_LOW (default 14)
#   NICE      niceness of every step (default 19)
#   UV_CACHE_DIR  the uv cache (uv's default when unset)
# One thread per worker.
set -e
export UV_LINK_MODE=copy OMP_NUM_THREADS=1
JOBS=${JOBS:-6}
JOBS_LOW=${JOBS_LOW:-4}
LOAD_MAX=${LOAD_MAX:-14}
NICE=${NICE:-19}
cmd=$1
D=$2
uvr() { nice -n "$NICE" uv run --frozen --directory "$D" --with matplotlib==3.11.2 python "$@"; }
stamp() { echo "[reproduce.sh] $(date '+%F %T %Z') $* load $(cut -d' ' -f1 /proc/loadavg)"; }
# run a step with its output in the log and on stdout, keeping its exit status (a pipe into tee would hide it)
logged() { set +e; "$@" > "$LOG.part" 2>&1; rc=$?; set -e; cat "$LOG.part" >> "$LOG"; cat "$LOG.part"; return $rc; }
case "$cmd" in
  setup)
    git clone -q "$3" "$D"
    git -C "$D" checkout -q "$4"
    uv sync --frozen --directory "$D"
    stamp "setup $(git -C "$D" rev-parse HEAD)"
    ;;
  group)
    G=$3
    L=${4:-0}
    J=$JOBS
    [ "$(cut -d. -f1 /proc/loadavg)" -gt "$LOAD_MAX" ] && J=$JOBS_LOW
    mkdir -p "$D/artifact/out/logs"
    LOG="$D/artifact/out/logs/$G.log"
    stamp "group $G start jobs $J limit $L" | tee -a "$LOG"
    uvr artifact/run.py "$G" --jobs "$J" --limit "$L" >> "$LOG" 2>&1
    stamp "group $G runs done" | tee -a "$LOG"
    logged uvr artifact/compare.py records "$G" --limit "$L"
    stamp "group $G end" | tee -a "$LOG"
    ;;
  final)
    mkdir -p "$D/artifact/out/logs"
    LOG="$D/artifact/out/logs/final.log"
    stamp "final start" | tee -a "$LOG"
    logged uvr artifact/t3_points.py || true
    logged uvr artifact/compare.py regen
    logged uvr artifact/checks.py || true
    logged uvr artifact/compare.py summary
    stamp "final end" | tee -a "$LOG"
    ;;
  *)
    echo "usage: reproduce.sh setup|group|final DIR ..." >&2
    exit 2
    ;;
esac

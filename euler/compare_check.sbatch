#!/bin/bash
#SBATCH --job-name=fm-cmpcheck
#SBATCH --cpus-per-task=1
#SBATCH --ntasks=1
#SBATCH --mem-per-cpu=1G
#SBATCH --time=05:30:00
#SBATCH --output=/cluster/home/lfiaschi/fleet_logs/cmpcheck_%j.out
#SBATCH --error=/cluster/home/lfiaschi/fleet_logs/cmpcheck_%j.err
#
# Compare check: T seconds after the real start of a variant solver job, compare its MIP gap with the gap of a reference run
# at the same Gurobi time, and cancel the variant if it is clearly worse.
# Run from /cluster/scratch/lfiaschi/fleet_management (the logs are logs/case_<JOBID>.out):
#   sbatch euler/compare_check.sbatch VARIANT_JOB REF_JOB [T=10800] [MARGIN=1.0]
# Local test (no waiting, no Slurm, no scancel; prints the decision):
#   bash euler/compare_check.sbatch --dry-run VARIANT_LOG REF_LOG [T] [MARGIN]
# Timing: all times count from the variant's start (sacct), not from the start of this check. The check wakes at
# start + T + 600 s (600 s = model build before Gurobi's clock starts). If the variant is no longer in the queue, it prints
# that the variant ended and does nothing.
# Evidence: for each log, root_solved = a line "Root relaxation: objective" exists; gap at T = the gap of the last node-table
# line with Gurobi time <= T ("-" counts as 100.0, no node line counts as 100.0).
# The variant CONTINUES if root_solved and gap_variant <= gap_reference + MARGIN (percentage points), else it is CANCELLED.
# Never cancels on missing information. Robustness against a hanging scratch disk: as in euler/root_check.sbatch (bounded
# commands in the background, retries every 60 s for up to 30 min). Exit code 0 in all cases.
# Cancel (since 21 Dec 2026): scancel --signal=INT --full VARIANT_JOB first (Gurobi stops, solve_case.py writes the result file with
# the best schedule), then up to 300 s of waiting for the job to end (CANCEL_INT_WAIT, CANCEL_INT_POLL for tests), then plain scancel.
# Output and error go to /cluster/home/lfiaschi/fleet_logs/ (create it with mkdir -p before the first submission).

NODELINE='^[[:space:]]*[H*]?[[:space:]]*[0-9]+[kKmM]?[[:space:]]+[0-9]+[kKmM]?[[:space:]].*[0-9]s$'

# node_at FILE T : prints "GAP TIME LINE" for the last node line with time <= T (GAP as a number, "-" -> 100.0);
# prints "100.0 none (no node line at or before T)" if there is none; prints "LASTTIME" separately via last_time
node_at() {
    awk -v T="$2" '
        /^[[:space:]]*[H*]?[[:space:]]*[0-9]+[kKmM]?[[:space:]]+[0-9]+[kKmM]?[[:space:]]/ && $NF ~ /^[0-9]+(\.[0-9]+)?s$/ {
            t = $NF; sub(/s$/, "", t); t += 0
            if (t <= T + 0) {
                g = $(NF-2); sub(/%$/, "", g)
                if (g == "-" || g !~ /^[0-9.]+$/) g = "100.0"
                best = g " " t " " $0
            }
        }
        END { if (best == "") print "100.0 none (no node line at or before T)"; else print best }' "$1" 2>/dev/null
}

# last_time FILE : Gurobi time of the last node line (0 if none)
last_time() {
    awk '
        /^[[:space:]]*[H*]?[[:space:]]*[0-9]+[kKmM]?[[:space:]]+[0-9]+[kKmM]?[[:space:]]/ && $NF ~ /^[0-9]+(\.[0-9]+)?s$/ {
            t = $NF; sub(/s$/, "", t); last = t + 0 }
        END { print last + 0 }' "$1" 2>/dev/null
}

# ---------------------------------------------------------------- bounded commands (as in root_check.sbatch)
DRY=0
B_READ=60; B_SLURM=60; B_CANCEL=120; RETRY_STEP=60; RETRY_MAX=1800
if [ "${1:-}" = "--dry-run" ]; then
    DRY=1
    B_READ=2; B_SLURM=2; B_CANCEL=3; RETRY_STEP=1; RETRY_MAX=${CMPCHECK_DRY_RETRY_MAX:-6}
fi
INT_WAIT=${CANCEL_INT_WAIT:-300}; INT_POLL=${CANCEL_INT_POLL:-10}   # time (s) that the variant gets to end after SIGINT; poll step (s)
NLD=${TMPDIR:-/tmp}/cmpcheck_${SLURM_JOB_ID:-$$}
mkdir -p "$NLD"
BSEQ=0; BFILE=""

bounded() {   # bounded SECS CMD... : runs CMD in the background, polls for its end; stdout in BFILE; 124 if not ended in time
    local secs=$1 p i=0 rc lim; shift
    lim=$((20 + secs - 1))
    BSEQ=$((BSEQ + 1)); p=$NLD/b$BSEQ; BFILE=$p.out
    ( rc=0; "$@" < /dev/null > "$p.out" 2> "$p.err" || rc=$?; echo "$rc" > "$p.rc.t"; mv -f "$p.rc.t" "$p.rc" ) > /dev/null 2>&1 &
    while [ ! -f "$p.rc" ]; do
        if (( i >= lim )); then
            echo "stalled after $secs s: $(printf '%s ' "$@" | cut -c1-200)"
            return 124
        fi
        if (( i < 20 )); then sleep 0.05; else sleep 1; fi
        i=$((i + 1))
    done
    rc=$(<"$p.rc")
    return "$rc"
}

retry() {   # retry SECS CMD... : bounded, repeated every RETRY_STEP s after a stall, for up to RETRY_MAX s; 124 if it still stalls
    local t0 rc
    t0=$(date +%s)
    while :; do
        rc=0; bounded "$@" || rc=$?
        if (( rc != 124 )); then return "$rc"; fi
        if (( $(date +%s) - t0 >= RETRY_MAX )); then return 124; fi
        sleep "$RETRY_STEP"
    done
}

readfile() { if [ -f "$1" ]; then cat "$1"; else return 3; fi; }

# getlog FILE DEST : copies the log into node-local storage DEST; 0 if read, 1 if not (a "no decision" message is printed)
getlog() {
    local rc=0
    retry "$B_READ" readfile "$1" || rc=$?
    case $rc in
        0) mv -f "$BFILE" "$2"; return 0;;
        3) echo "no decision: the log $1 does not exist"; return 1;;
        124) echo "no decision: the log $1 could not be read (still stalled after $RETRY_MAX s of retries)"; return 1;;
        *) echo "no decision: the log $1 could not be read (status $rc)"; return 1;;
    esac
}

# decide VLOCAL RLOCAL T MARGIN : prints the evidence and the decision; sets DECISION to continue or cancel
decide() {
    local v=$1 r=$2 T=$3 M=$4 vroot rroot vl rl vg rg vt rt
    vroot=no; grep -q '^Root relaxation: objective' "$v" && vroot=yes
    rroot=no; grep -q '^Root relaxation: objective' "$r" && rroot=yes
    vl=$(node_at "$v" "$T"); rl=$(node_at "$r" "$T")
    vg=${vl%% *}; rg=${rl%% *}
    echo "variant root solved: $vroot; reference root solved: $rroot"
    vt=${vl#* }; vt=${vt%% *}; rt=${rl#* }; rt=${rt%% *}
    vl=${vl#* }; vl=${vl#* }; rl=${rl#* }; rl=${rl#* }
    echo "variant   node line used (time ${vt}s, gap ${vg}%): ${vl}"
    echo "reference node line used (time ${rt}s, gap ${rg}%): ${rl}"
    if [ "$vroot" != yes ]; then
        DECISION=cancel
        echo "DECISION: CANCEL: the variant has not solved its root relaxation (no line 'Root relaxation: objective')"
    elif awk -v a="$vg" -v b="$rg" -v m="$M" 'BEGIN { exit !(a + 0 <= b + m + 1e-9) }'; then
        DECISION=continue
        echo "DECISION: CONTINUE: variant gap $vg <= reference gap $rg + margin $M"
    else
        DECISION=cancel
        echo "DECISION: CANCEL: variant gap $vg > reference gap $rg + margin $M"
    fi
}

if (( DRY )); then
    VLOG=${2:?usage: bash compare_check.sbatch --dry-run VARIANT_LOG REF_LOG [T] [MARGIN]}
    RLOG=${3:?usage: bash compare_check.sbatch --dry-run VARIANT_LOG REF_LOG [T] [MARGIN]}
    T=${4:-10800}; MARGIN=${5:-1.0}
    echo "START dry-run at $(date): variant $VLOG, reference $RLOG, T=$T, margin=$MARGIN"
    if getlog "$VLOG" "$NLD/vlog" && getlog "$RLOG" "$NLD/rlog"; then
        rt=$(last_time "$NLD/rlog")
        if awk -v a="$rt" -v t="$T" 'BEGIN { exit !(a + 0 < t + 0) }'; then
            echo "note: the reference's last node line is at ${rt}s, before T (the real run would wait for it); its last line is used"
        fi
        decide "$NLD/vlog" "$NLD/rlog" "$T" "$MARGIN"
        if [ "$DECISION" = cancel ]; then echo "(dry run: no scancel)"; fi
    fi
    echo "END $(date)"
    exit 0
fi

VJOB=${1:?usage: sbatch euler/compare_check.sbatch VARIANT_JOB REF_JOB [T=10800] [MARGIN=1.0]}
RJOB=${2:?usage: sbatch euler/compare_check.sbatch VARIANT_JOB REF_JOB [T=10800] [MARGIN=1.0]}
T=${3:-10800}; MARGIN=${4:-1.0}
echo "START compare check at $(date): variant $VJOB, reference $RJOB, T=$T s, margin=$MARGIN"

# 1. real start of the variant (it may still be pending: wait up to 3 h)
VSTART=""; t0=$(date +%s)
while :; do
    rc=0
    retry "$B_SLURM" sacct -n -X -P -j "$VJOB" -o Start || rc=$?
    if (( rc == 0 )); then
        s=$(head -n 1 "$BFILE" | tr -d '[:space:]')
        if [ -n "$s" ] && [ "$s" != Unknown ] && [ "$s" != None ]; then
            VSTART=$(date -d "$s" +%s 2>/dev/null) && break
            VSTART=""
        fi
    elif (( rc == 124 )); then
        echo "no decision: the start time of job $VJOB could not be read (sacct still stalled after $RETRY_MAX s of retries)"
        echo "END $(date)"; exit 0
    fi
    if (( $(date +%s) - t0 >= 10800 )); then
        echo "no decision: job $VJOB has not started after 3 h of waiting"
        echo "END $(date)"; exit 0
    fi
    sleep 60
done
echo "variant started at $(date -d "@$VSTART")"

# 2. sleep until start + T + 600 s
now=$(date +%s); wake=$((VSTART + T + 600))
if (( wake > now )); then sleep $((wake - now)); fi

# 3. is the variant still in the queue?
rc=0
retry "$B_SLURM" squeue -h -j "$VJOB" || rc=$?
if (( rc == 124 )); then
    echo "no decision: the state of job $VJOB could not be read (squeue still stalled after $RETRY_MAX s of retries)"
    echo "END $(date)"; exit 0
fi
if (( rc != 0 )) || [ -z "$(cat "$BFILE" 2>/dev/null)" ]; then
    rc=0
    retry "$B_SLURM" sacct -n -X -P -j "$VJOB" -o State || rc=$?
    st=""
    if (( rc == 0 )); then st=$(head -n 1 "$BFILE"); fi
    echo "job $VJOB has already ended (sacct state: ${st:-unavailable}); nothing to do"
    echo "END $(date)"; exit 0
fi

# 4. read both logs; wait for the reference to reach T
VLOG="logs/case_${VJOB}.out"; RLOG="logs/case_${RJOB}.out"
getlog "$VLOG" "$NLD/vlog" || { echo "END $(date)"; exit 0; }
getlog "$RLOG" "$NLD/rlog" || { echo "END $(date)"; exit 0; }
w0=$(date +%s)
while :; do
    rt=$(last_time "$NLD/rlog")
    if awk -v a="$rt" -v t="$T" 'BEGIN { exit !(a + 0 >= t + 0) }'; then break; fi
    if (( $(date +%s) - w0 >= 3600 )); then
        echo "note: the reference's last node line is at ${rt}s, before T=$T s after 60 min of waiting; its last line is used"
        break
    fi
    sleep 300
    getlog "$RLOG" "$NLD/rlog" || { echo "END $(date)"; exit 0; }
done

# 5. decision
decide "$NLD/vlog" "$NLD/rlog" "$T" "$MARGIN"
if [ "$DECISION" = cancel ]; then
    ok=0
    # SIGINT first (--full: to every process of the batch step, so to the Python process): Gurobi stops and solve_case.py writes
    # the result file with its best schedule. Then up to INT_WAIT s of waiting; the plain scancel follows if the job still runs.
    rc=0
    bounded "$B_CANCEL" scancel --signal=INT --full "$VJOB" || rc=$?
    if (( rc == 0 )); then
        echo "SIGINT sent to job $VJOB; waiting up to $INT_WAIT s for it to end"
        t0=$(date +%s)
        while (( $(date +%s) - t0 < INT_WAIT )); do
            sleep "$INT_POLL"
            rc=0; bounded "$B_SLURM" squeue -h -j "$VJOB" || rc=$?
            if (( rc == 0 )) && [ -z "$(cat "$BFILE" 2>/dev/null)" ]; then ok=1; break; fi
            if (( rc != 0 && rc != 124 )) && grep -qi 'invalid job id' "${BFILE%.out}.err" 2>/dev/null; then ok=1; break; fi
        done
        if (( ok )); then echo "job $VJOB ended after SIGINT"; else echo "job $VJOB still running $INT_WAIT s after SIGINT: plain scancel"; fi
    else
        echo "scancel --signal=INT did not complete (status $rc): plain scancel"
    fi
    for i in 1 2 3 4 5 6 7 8 9 10; do
        if (( ok )); then break; fi
        rc=0
        bounded "$B_CANCEL" scancel "$VJOB" || rc=$?
        if (( rc == 0 )); then ok=1; break; fi
        echo "scancel attempt $i did not complete (status $rc)"
        sleep "$RETRY_STEP"
    done
    if (( ok )); then echo "cancelled job $VJOB"; else echo "scancel did not complete after 10 attempts: job $VJOB is not confirmed cancelled"; fi
fi
echo "END $(date)"
exit 0

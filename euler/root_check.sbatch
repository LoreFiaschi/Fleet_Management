#!/bin/bash
#SBATCH --job-name=fm-rootcheck
#SBATCH --cpus-per-task=1
#SBATCH --ntasks=1
#SBATCH --mem-per-cpu=1G
#SBATCH --time=05:30:00
#SBATCH --output=/cluster/home/lfiaschi/fleet_logs/rootcheck_%j.out
#SBATCH --error=/cluster/home/lfiaschi/fleet_logs/rootcheck_%j.err
#
# Root check: WAIT_SECONDS (default 14400, 4 h) after the start of a solver job, cancel it if it has not left the root node.
# The job has left the root if its log logs/case_<JOBID>.out has a Gurobi node line with nodes explored >= 1
# (node lines start with spaces, "H" or "*"; the first column can be abbreviated, like "10k").
# Start it so that it begins together with the solver job (run from /cluster/scratch/lfiaschi/fleet_management):
#   sbatch --dependency=after:<JOBID> euler/root_check.sbatch <JOBID> [WAIT_SECONDS=14400]
# The time limit is WAIT 4 h plus a margin of 1.5 h for the retries below; for a longer WAIT, give --time on the command line.
# Local test (no sleep, no squeue, no scancel; prints the decision):
#   bash euler/root_check.sbatch --dry-run <LOGFILE>
# Dry-run stall tests: ROOTCHECK_STALL_READS=N makes the first N reads of the log stall (sleep longer than the 2 s deadline);
# ROOTCHECK_DRY_RETRY_MAX=S is the time (default 6 s) during which a stalled read is retried every second.
# Exit code 0 in all cases.
# Cancel (since 21 Dec 2026): scancel --signal=INT --full JOBID first (Gurobi stops, solve_case.py writes the result file with the
# best schedule), then up to 300 s of waiting for the job to end (CANCEL_INT_WAIT, CANCEL_INT_POLL for tests), then the plain scancel.
#
# Robustness against a hanging scratch disk (15 Dec 2026): on the night of 14-15 Dec 2026 the previous version blocked while
# reading a solver log on /cluster/scratch (Lustre) until Slurm cancelled it at the time limit ("Container ... has 2 processes,
# giving up"): a command blocked in disk I/O ignores signals. Now squeue, sacct, scancel and the read of the log run through
# bounded SECONDS CMD (60 s for a read or a query, 120 s for scancel): CMD runs in the background with its output in node-local
# storage, and if it has not ended in time it is left behind and the script goes on. A read or a query that stalls is retried
# every 60 s for up to 30 minutes. If the log (or the job state) still cannot be read, the script prints "no decision: ..." and
# does not cancel: a stalled read never cancels a run. The log is read once, as a copy in node-local storage.
# The output and error of this job go to /cluster/home/lfiaschi/fleet_logs/ (another file system than the scratch disk;
# create the folder with mkdir -p before the first submission).

NODELINE='^[[:space:]]*[H*]?[[:space:]]*[0-9]+[kKmM]?[[:space:]]+[0-9]+[kKmM]?[[:space:]].*[0-9]s$'   # a node line of the Gurobi table, ending with the time

# first_node FILE : the first node line with nodes explored >= 1 (empty if none)
first_node() {
    awk '
        /^[[:space:]]*[H*]?[[:space:]]*[0-9]+[kKmM]?[[:space:]]+[0-9]+[kKmM]?[[:space:]]/ && $NF ~ /^[0-9]+(\.[0-9]+)?s$/ {
            l = $0; sub(/^[[:space:]]*[H*]?[[:space:]]*/, "", l); split(l, a, " ")
            if (a[1] ~ /[kKmM]$/ || a[1] + 0 >= 1) { print $0; exit }
        }' "$1" 2>/dev/null
}

# last_node FILE : the last node line (empty if none)
last_node() {
    grep -E "$NODELINE" "$1" 2>/dev/null | tail -n 1
}

# decide FILE : prints "left" or "notleft" with the evidence lines; returns 0 if left, 1 if not
decide() {
    local f=$1 first last
    first=$(first_node "$f")
    last=$(last_node "$f")
    if [ -n "$first" ]; then
        echo "continues: left the root"
        echo "first node line with nodes explored >= 1: $first"
        echo "last node line: $last"
        return 0
    else
        return 1
    fi
}

# ---------------------------------------------------------------- bounded commands
DRY=0
B_READ=60; B_SLURM=60; B_CANCEL=120; RETRY_STEP=60; RETRY_MAX=1800   # deadlines (s) of a read or a query, of scancel; retry every RETRY_STEP s for up to RETRY_MAX s
if [ "${1:-}" = "--dry-run" ]; then
    DRY=1
    B_READ=2; B_SLURM=2; B_CANCEL=3; RETRY_STEP=1; RETRY_MAX=${ROOTCHECK_DRY_RETRY_MAX:-6}
fi
NLD=${TMPDIR:-/tmp}/rootcheck_${SLURM_JOB_ID:-$$}
mkdir -p "$NLD"
BSEQ=0; BFILE=""
if (( DRY )); then echo "${ROOTCHECK_STALL_READS:-0}" > "$NLD/stall_left"; fi

bounded() {   # bounded SECS CMD... : runs CMD in the background (stdout and stderr in node-local files) and polls for its end.
    # Returns the status of CMD, its stdout is in the file BFILE; returns 124 if CMD has not ended after SECS s: CMD is then
    # left behind (a command blocked in disk I/O cannot be killed) and the stall is printed.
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

INT_WAIT=${CANCEL_INT_WAIT:-300}; INT_POLL=${CANCEL_INT_POLL:-10}   # time (s) that the job gets to end after SIGINT; poll step (s)

cancel_job() {   # cancel_job JOB : SIGINT first (solve_case.py then writes its best schedule), plain scancel if the job is still running after INT_WAIT s
    # --full sends the signal to every process of the batch step, so also to the Python process (--batch would reach only the shell).
    # Returns 0 if the job ended or the plain scancel completed, else the status of the plain scancel.
    local job=$1 rc=0 t0
    bounded "$B_CANCEL" scancel --signal=INT --full "$job" || rc=$?
    if (( rc == 0 )); then
        echo "SIGINT sent to job $job; waiting up to $INT_WAIT s for it to end"
        t0=$(date +%s)
        while (( $(date +%s) - t0 < INT_WAIT )); do
            sleep "$INT_POLL"
            rc=0; bounded "$B_SLURM" squeue -h -j "$job" || rc=$?
            if (( rc == 0 )) && [ -z "$(cat "$BFILE" 2>/dev/null)" ]; then echo "job $job ended after SIGINT"; return 0; fi
            if (( rc != 0 && rc != 124 )) && grep -qi 'invalid job id' "${BFILE%.out}.err" 2>/dev/null; then echo "job $job ended after SIGINT"; return 0; fi
        done
        echo "job $job still running $INT_WAIT s after SIGINT: plain scancel"
    else
        echo "scancel --signal=INT did not complete (status $rc): plain scancel"
    fi
    rc=0
    retry "$B_CANCEL" scancel "$job" || rc=$?
    return "$rc"
}

readfile() {   # readfile FILE : prints the log; status 3 if it does not exist; in the dry run the first reads can be made to stall
    local n
    if (( DRY )); then
        n=$(cat "$NLD/stall_left" 2>/dev/null || echo 0)
        if (( n > 0 )); then echo $((n - 1)) > "$NLD/stall_left"; sleep 15; fi
    fi
    if [ -f "$1" ]; then cat "$1"; else return 3; fi
}

# getlog FILE : copies the log into node-local storage (variable LOCALLOG); returns 0 if it was read, 1 if not (a message is printed)
getlog() {
    local rc=0
    retry "$B_READ" readfile "$1" || rc=$?
    case $rc in
        0) LOCALLOG=$NLD/log_copy; mv -f "$BFILE" "$LOCALLOG"; return 0;;
        3) echo "no decision: the log $1 does not exist"; return 1;;
        124) echo "no decision: the log could not be read (still stalled after $RETRY_MAX s of retries)"; return 1;;
        *) echo "no decision: the log could not be read (status $rc)"; return 1;;
    esac
}

if (( DRY )); then
    LOGFILE=${2:?usage: bash root_check.sbatch --dry-run LOGFILE}
    echo "START dry-run on $LOGFILE at $(date)"
    if getlog "$LOGFILE"; then
        if decide "$LOCALLOG"; then :; else
            echo "cancelled: has not left the root after WAIT_SECONDS s (dry run: no scancel)"
            l=$(last_node "$LOCALLOG")
            echo "last node line: ${l:-no node line}"
        fi
    fi
    echo "END $(date)"
    exit 0
fi

JOBID=${1:?usage: sbatch --dependency=after:JOBID euler/root_check.sbatch JOBID [WAIT_SECONDS]}
WAIT=${2:-14400}
echo "START root check of job $JOBID at $(date), waiting $WAIT s"
sleep "$WAIT"

rc=0
retry "$B_SLURM" squeue -h -j "$JOBID" || rc=$?
if (( rc == 124 )); then
    echo "no decision: the state of job $JOBID could not be read (squeue still stalled after $RETRY_MAX s of retries)"
    echo "END $(date)"
    exit 0
fi
if (( rc != 0 )) || [ -z "$(cat "$BFILE" 2>/dev/null)" ]; then
    rc=0
    retry "$B_SLURM" sacct -n -X -P -j "$JOBID" -o State || rc=$?
    st=""
    if (( rc == 0 )); then st=$(head -n 1 "$BFILE"); fi
    echo "job $JOBID has already ended (sacct state: ${st:-unavailable})"
    echo "END $(date)"
    exit 0
fi

LOGFILE="logs/case_${JOBID}.out"
if getlog "$LOGFILE"; then
    if decide "$LOCALLOG"; then :; else
        rc=0
        cancel_job "$JOBID" || rc=$?
        if (( rc == 0 )); then
            echo "cancelled: has not left the root after $WAIT s"
        else
            echo "has not left the root after $WAIT s, but scancel did not complete (status $rc): the job is not confirmed cancelled"
        fi
        l=$(last_node "$LOCALLOG")
        echo "last node line: ${l:-no node line}"
    fi
fi
echo "END $(date)"
exit 0

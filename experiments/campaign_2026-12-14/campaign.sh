#!/bin/bash
# Master script of the overnight campaign of solver and simulator runs on Euler (14 Dec 2026).
#
# Run from /cluster/scratch/lfiaschi/fleet_management, as a Slurm job (campaign.sbatch) or by hand:
#   bash experiments/campaign_2026-12-14/campaign.sh [--out DIR] [--poll SECONDS]
# Test on the workstation (no Slurm, no Gurobi): the commands sbatch, squeue, sacct and scancel are replaced by stubs
# and the logs are read from a folder DIR with one file per run id (S1.out ... S5.out, L1.out, L1b.out, L2.out ... L5.out):
#   bash campaign.sh --dry-run --logs DIR [--out OUTDIR]
# Optional files in the logs folder, for the dry run: <id>.state holds the final Slurm state of that job
# (default: COMPLETED when the log has an "END" line with exit=0, FAILED otherwise, RUNNING when it has no "END" line);
# <id>.out.after_NNNNN (NNNNN zero-padded) is appended to the log once the virtual clock has reached NNNNN seconds.
# In the dry run the clock is virtual: each poll adds --poll seconds (default 120) and nothing sleeps.
#
# Decisions (all written with their evidence to campaign_log.md):
#   Stage 1: five screens S1 (F1+Roff), S2 (F1+Rdef), S3 (F1+Rfast), S4 (F0+Roff) of 300 s and S5 (F2+Roff) of 1200 s.
#            A screen passes when its log has a "Root relaxation: objective" line (the node count is only reported).
#   Stage 2: every run has the limit 28800 s (8 h) and Slurm time = limit + 30 min, all with the start BASE.
#            L1 = F1 + Rdef if S2 passed, else F1 + Rfast if S3 passed, else L1 is skipped.
#            L1b = F1 + Roff if S1 passed; L2 = L1b + O5a and L3 = L1b + O5b if S1 passed.
#            L4 = F2 + Roff if S5 passed; L5 = F0 + Roff if S4 passed.
#            If no stage-2 run is submitted, the master logs it and goes to the end.
#   Watchdog: at minute 10 of the run (measured from the first poll that sees it running) every stage-2 run is cancelled
#            only if its log has no "Root relaxation: objective" line at that time. The Pinf of the last "Push phase
#            complete" line is no reason. Exception: while the log has "Starting NoRel heuristic" and neither
#            "NoRel heuristic complete" nor a root relaxation line, the check is postponed; the 10-minute clock then
#            starts at the poll that first sees one of them (with --fast the NoRel heuristic may run 15 % of the time
#            limit before the root LP).
#   Root check at hour 4 (same clock as the watchdog, from the first poll that sees the run running): a stage-2 run is
#            cancelled if its log has no branch-and-bound node line with nodes explored >= 1 (the node lines can start with
#            spaces, "H" or "*"). Otherwise it continues to its own limit. The runs do not slow each other, so there is
#            no other cancellation. The 14400 s stage 3 (X1) does not exist any more.
# Outputs in --out (default: the folder of this script): campaign_log.md, results.csv, results.md.
# The simulator jobs are chained with Slurm dependencies; the master records their job ids and final states.
#
# Smoke test of the whole campaign on Euler, tiny (use the job with --time=02:00:00, see campaign.sbatch):
#   bash campaign.sh --smoke [--smoke-force-pass] [--out DIR]
#   --smoke            every solver run has 8 cpus; limits S1-S4 60 s, S5 90 s, stage 2 240 s (Slurm time = limit + 10 min);
#                      watchdog after 60 s of running; root check after 120 s of running (it will normally cancel the
#                      runs); the gap columns read the times 60 s and 120 s; poll every 30 s;
#                      simulator: line 99 only (energy, damage; n_seeds=1), then one validation of line 83 with 10 runs;
#                      outputs in the folder smoke/ beside this script (never the real campaign folder)
#   --smoke-force-pass treat S1, S2, S3 and S5 as passed (so L1, L1b, L2, L3, L4 run); S4 keeps its own result
# The real mode is unchanged when --smoke is absent.
#
# Robustness against a hanging scratch disk (15 Dec 2026). On the night of 14-15 Dec 2026 a write to campaign_log.md on
# /cluster/scratch (Lustre) blocked for five hours and the master printed nothing more; a command blocked in disk I/O
# ignores signals, so "timeout CMD" does not help. Now every command that touches the scratch disk or Slurm (reading a
# solver log, squeue, sacct, scancel, sbatch, copying to the output folder) runs through bounded SECONDS CMD: it runs in the
# background with its output in node-local storage, and if it has not ended after SECONDS s it is left behind, logged as
# "stalled" and counted. A stalled read or query means "no information in this poll": the watchdog, the root check and the
# screen decisions are postponed (and logged) and retried at the next poll, never taken on missing information. A stalled
# scancel is retried at the next poll; a stalled sbatch is retried once after one poll interval, then logged as not submitted.
# The log and the results are written node-locally (TMPDIR) and copied to --out at the end of every poll and at the end (up
# to 10 min). A heartbeat line (time, running runs, number of stalled commands) is logged every 30 minutes.
# In the dry run the deadlines are 4 s, and the files <id>.stall_until (reads of that log) and copy.stall_until (copies) in
# the logs folder make those commands stall while the virtual clock is below the number in the file.

set -euo pipefail

DRY=0; LOGS=""; OUT=""; POLL=""; WDMIN=600; RCSEC=14400; DEADLINE_SEC=48600   # the Slurm job has 14 h; the master stops waiting after 13.5 h
SMOKE=0; SMOKE_PASS=0
while (( $# )); do
    case $1 in
        --dry-run) DRY=1; shift;;
        --logs) LOGS=$2; shift 2;;
        --out) OUT=$2; shift 2;;
        --poll) POLL=$2; shift 2;;
        --smoke) SMOKE=1; shift;;
        --smoke-force-pass) SMOKE_PASS=1; shift;;
        -h|--help) sed -n 2,56p "$0"; exit 0;;
        *) echo "unknown argument: $1" >&2; exit 2;;
    esac
done
if (( ! SMOKE && SMOKE_PASS )); then echo "--smoke-force-pass needs --smoke" >&2; exit 2; fi
if (( SMOKE )); then
    [ -n "$POLL" ] || POLL=30
    WDMIN=60; RCSEC=120; DEADLINE_SEC=5400   # the smoke job has 2 h; the master stops waiting after 1 h 30 min
else
    [ -n "$POLL" ] || POLL=120
fi
abspath() { case $1 in /*|?:*) printf '%s' "$1";; *) printf '%s/%s' "$PWD" "$1";; esac; }   # no access to the disk
SCRIPTDIR=$(abspath "$(dirname "$0")")
if (( DRY )); then
    [ -n "$LOGS" ] || { echo "--dry-run needs --logs DIR" >&2; exit 2; }
    [ -n "$OUT" ] || OUT=./dry_out
elif (( SMOKE )); then
    [ -n "$OUT" ] || OUT=$SCRIPTDIR/smoke
else
    [ -n "$OUT" ] || OUT=$SCRIPTDIR
fi
OUT=$(abspath "$OUT")
[ -z "$LOGS" ] || LOGS=$(abspath "$LOGS")
# node-local storage: the log and the results are written here and copied to $OUT
if (( DRY )); then
    NLD=$(mktemp -d "${TMPDIR:-/tmp}/campaign_dry.XXXXXX")
else
    NLD=${TMPDIR:-/tmp}/campaign_${SLURM_JOB_ID:-$$}
    mkdir -p -m 700 "$NLD"
fi
LOGF=$OUT/campaign_log.md          # destination on the scratch disk
LOGL=$NLD/campaign_log.md          # the log as it is written (node-local)

# ---------------------------------------------------------------- bounded commands
B_READ=60; B_SLURM=60; B_SUBMIT=120; B_COPY=60; FINAL_WAIT=600   # deadlines (s) of reads, Slurm queries, sbatch and scancel, copies; wait for the final copy
if (( DRY )); then B_READ=4; B_SLURM=4; B_SUBMIT=4; B_COPY=4; FINAL_WAIT=20; fi
STALLS=0; BSEQ=0; BFILE=""; BPFX=""; BQUIET=0; FINAL=0; SKIPFS=0
bounded() {   # bounded SECS CMD... : runs CMD in the background (stdout and stderr in node-local files) and polls for its end.
    # Returns the status of CMD, its stdout is in the file BFILE; returns 124 if CMD has not ended after SECS s: CMD is then
    # left behind (a command blocked in disk I/O cannot be killed), counted in STALLS and logged.
    local secs=$1 p i=0 rc lim; shift
    lim=$((20 + secs - 1))
    BSEQ=$((BSEQ + 1)); p=$NLD/b$BSEQ; BPFX=$p; BFILE=$p.out
    ( rc=0; "$@" < /dev/null > "$p.out" 2> "$p.err" || rc=$?; echo "$rc" > "$p.rc.t"; mv -f "$p.rc.t" "$p.rc" ) > /dev/null 2>&1 &
    while [ ! -f "$p.rc" ]; do
        if (( i >= lim )); then
            STALLS=$((STALLS + 1))
            if (( FINAL )); then SKIPFS=1; fi
            say "stalled after $secs s: $(printf '%s ' "$@" | cut -c1-200)"
            return 124
        fi
        if (( i < 20 )); then sleep 0.05; else sleep 1; fi
        i=$((i + 1))
    done
    rc=$(<"$p.rc")
    if (( ! BQUIET )) && [ -s "$p.err" ]; then cat "$p.err" >&2; fi
    return "$rc"
}
bounded_q() { local rc=0; BQUIET=1; bounded "$@" || rc=$?; BQUIET=0; return "$rc"; }   # the same, stderr of CMD dropped

# ---------------------------------------------------------------- settings of the campaign
INPUT=case_runs/week65e.h5
BASE="--start case_runs/week65e_start.npz"
F0=""
F1="--relaxation-rows --v3-form drop"
F2="--relaxation-rows"
ROFF="--gurobi-param Cuts=0 --gurobi-param DegenMoves=0 --gurobi-param Heuristics=0"
RDEF=""
RFAST="--fast"
O5A="--branch-priority replacement=30,repair=20,depot=10,mission=0"
O5B="--partition vehicles --vehicle-groups-by-class --partition-place 6"
LINES="31 89 70 67 83 99 76 42"
SIMTAG="--tag check --set n_seeds=2"
TL_S=300; TL_S5=1200; TL_L=28800              # time limits of the solver runs (s)
WALL_MARGIN=1800                              # Slurm time = limit + margin (s)
SOLVER_CPUS=""                                # sbatch option of the number of cpus ("" = the default of run_case.sbatch)
GAP_T1=3600; GAP_T2=14400                     # the times of the columns "gap 1 h" and "gap 4 h" (s)
VRUNS=100
if (( SMOKE )); then
    TL_S=60; TL_S5=90; TL_L=240
    WALL_MARGIN=600
    SOLVER_CPUS="--cpus-per-task=8"
    GAP_T1=60; GAP_T2=120
    LINES="99"
    SIMTAG="--tag smoke --set n_seeds=1"
    VRUNS=10
fi

# ---------------------------------------------------------------- clock
VCLOCK=0
T0=0
now() { if (( DRY )); then echo "$VCLOCK"; else date +%s; fi; }
stamp() { if (( DRY )); then printf 'T+%05ds' "$VCLOCK"; else date '+%Y-%m-%d %H:%M:%S'; fi; }
nap() { if (( DRY )); then VCLOCK=$((VCLOCK + POLL)); else sleep "$POLL"; fi; }
T0=$(now)
DEADLINE=$((T0 + DEADLINE_SEC))
DEADLINE_HIT=0
RCLABEL="hour $((RCSEC / 3600))"; if (( SMOKE )); then RCLABEL="the root check (${RCSEC} s)"; fi

# ---------------------------------------------------------------- log of decisions
say() { printf -- '- **%s** %s\n' "$(stamp)" "$*" | tee -a "$LOGL"; }   # to the node-local log and stdout; sync_out copies it
decide() { say "DECISION: $*"; }
evid_grep() {   # evid_grep PATTERN FILE : the matching lines of a (node-local copy of a) log, as evidence under the last bullet
    local m
    m=$(grep -E "$1" "$2" 2>/dev/null | cut -c1-200 | tail -n 8 || true)
    if [ -z "$m" ]; then m="(no line of the log matches '$1')"; fi
    { echo; printf '%s\n' "$m" | sed 's/^/      /'; echo; } | tee -a "$LOGL"
}
fs_copy() {   # fs_copy SRC DST : copy to the scratch disk through a part file; in the dry run it can be made to stall
    if (( DRY )); then
        if [ -f "$LOGS/copy.stall_until" ] && (( VCLOCK < $(cat "$LOGS/copy.stall_until") )); then
            echo "$VCLOCK stall $(basename "$2")" >> "$OUT/.dry/copies.txt"; sleep 15; return 1
        fi
        echo "$VCLOCK ok $(basename "$2")" >> "$OUT/.dry/copies.txt"
    fi
    cp -f "$1" "$2.part$BSEQ" && mv -f "$2.part$BSEQ" "$2"
}
sync_out() {   # copy the node-local log to the output folder; a copy that stalls is abandoned and retried at the next poll
    local rc=0
    bounded_q "$B_COPY" fs_copy "$LOGL" "$LOGF" || rc=$?
    if (( rc != 0 && rc != 124 )); then say "copy of the log to $LOGF failed (status $rc); retried at the next poll"; fi
    return 0
}
LASTHB=$T0; HB=1800
heartbeat() {   # a line in the log every 30 minutes: time, running runs, stalled commands so far
    local id r=""
    if (( $(now) - LASTHB < HB )); then return 0; fi
    LASTHB=$(now)
    for id in "${ORDER[@]}"; do if [ -n "${STARTT[$id]}" ] && [ -z "${ENDT[$id]}" ]; then r="$r $id"; fi; done
    say "heartbeat: running:${r:- none}; stalled commands so far: $STALLS"
}
squeeze() { echo $*; }
commas() { sed -E ':a;s/^([0-9]+)([0-9]{3})/\1,\2/;ta' <<<"$1"; }
isnum() { [[ $1 =~ ^[0-9]+(\.[0-9]+)?([eE][+-]?[0-9]+)?$ ]]; }

# ---------------------------------------------------------------- stubs of the dry run
dry_log() {   # dry_log ID : the log of a run at the virtual time now: <id>.out plus the files <id>.out.after_NNNNN already reached
    local id=$1 src="$LOGS/$1.out" dst="$OUT/.dry/$1.log" a t
    if [ ! -f "$src" ]; then echo "$src"; return 0; fi
    cp "$src" "$dst"
    for a in "$LOGS/$id.out.after_"*; do
        [ -f "$a" ] || continue
        t=${a##*after_}
        if (( VCLOCK >= 10#$t )); then cat "$a" >> "$dst"; fi
    done
    echo "$dst"
}
dry_state() {   # id -> RUNNING, COMPLETED, FAILED, CANCELLED or the content of <id>.state
    local id=$1 f rc
    if [ -f "$OUT/.dry/$id.cancelled" ]; then echo CANCELLED; return 0; fi
    if [ -f "$LOGS/$id.state" ]; then tr -d ' \r\n' < "$LOGS/$id.state"; echo; return 0; fi
    if [ "${KIND[$id]:-}" = sim ]; then echo COMPLETED; return 0; fi
    f=$(dry_log "$id")
    if [ -f "$f" ] && grep -q '^END ' "$f"; then
        rc=$(sed -nE 's/^END .* exit=([0-9]+).*/\1/p' "$f" | tail -n1 || true)
        if [ "${rc:-0}" = 0 ]; then echo COMPLETED; else echo FAILED; fi
        return 0
    fi
    echo RUNNING
}
readfile() {   # readfile ID FILE : prints a solver log; status 3 if it does not exist; in the dry run it can be made to stall
    if (( DRY )) && [ -f "$LOGS/$1.stall_until" ] && (( VCLOCK < $(cat "$LOGS/$1.stall_until") )); then sleep 15; fi
    if [ -f "$2" ]; then cat "$2"; else return 3; fi
}
if (( DRY )); then
    mkdir -p "$OUT/.dry"; rm -f "$OUT/.dry/"*
    sbatch() {
        local n; n=$(cat "$OUT/.dry/counter" 2>/dev/null || echo 1000); n=$((n + 1)); echo "$n" > "$OUT/.dry/counter"
        echo "[dry-run] sbatch $* -> job $n" >&2
        echo "$n"
    }
    squeue() {
        local j="" id s
        while (( $# )); do if [ "$1" = -j ]; then j=$2; fi; shift; done
        id=$(cat "$OUT/.dry/job_$j" 2>/dev/null) || return 1
        s=$(dry_state "$id")
        case $s in RUNNING|PENDING) echo "$s";; esac
    }
    sacct() {
        local j="" id
        while (( $# )); do if [ "$1" = -j ]; then j=$2; fi; shift; done
        id=$(cat "$OUT/.dry/job_$j" 2>/dev/null) || return 1
        dry_state "$id"
    }
    scancel() {
        local id; id=$(cat "$OUT/.dry/job_$1")
        echo "[dry-run] scancel $1 ($id)" >&2
        : > "$OUT/.dry/$id.cancelled"
    }
fi

# ---------------------------------------------------------------- registry of runs
declare -A KIND STAGE OPTS TLIM JOB SUBM SKIP WD WDDONE WDBASE WDPOST STARTT ENDT FSTATE PASS SCREEN RC RCDONE
declare -A ROOTY ROOTT NODES FNODE BOBJ BBD FGAP G18 G36
declare -A LF LOGST POSTP CANCELPEND   # node-local copy of the log and its state (ok, missing, stalled), postponement flag, scancel to retry
ORDER=()
reg() {   # reg ID KIND STAGE
    ORDER+=("$1"); KIND[$1]=$2; STAGE[$1]=$3
    OPTS[$1]=""; TLIM[$1]=""; JOB[$1]=""; SUBM[$1]=0; SKIP[$1]="skipped: not reached"
    WD[$1]=""; WDDONE[$1]=0; WDBASE[$1]=""; WDPOST[$1]=0; STARTT[$1]=""; ENDT[$1]=""; FSTATE[$1]=""; PASS[$1]=0; SCREEN[$1]=""
    RC[$1]="-"; RCDONE[$1]=0
    LF[$1]=""; LOGST[$1]=""; POSTP[$1]=0; CANCELPEND[$1]=0
}
for id in S1 S2 S3 S4 S5; do reg $id solver 1; done
for id in L1 L1b L2 L3 L4 L5; do reg $id solver 2; done
for l in $LINES; do reg E$l sim 0; reg D$l sim 0; done
reg VW sim 0; reg VL sim 0

logpath() {
    local id=$1
    if (( DRY )); then dry_log "$id"
    elif [ "${KIND[$id]}" = sim ]; then echo "logs/sim_${JOB[$id]}.out"
    else echo "logs/case_${JOB[$id]}.out"; fi
}

getlog() {   # getlog ID : copies the log of a run to node-local storage: LF[ID] is the copy, LOGST[ID] is ok, missing or stalled
    # (a copy is never made in place of a read that stalled). Returns 1 if the log could not be read.
    local id=$1 rc=0
    LF[$id]=""; LOGST[$id]=stalled
    if (( SKIPFS )); then return 1; fi
    bounded_q "$B_READ" readfile "$id" "$(logpath "$id")" || rc=$?
    case $rc in
        0) mv -f "$BFILE" "$NLD/log_$id"; LF[$id]=$NLD/log_$id; LOGST[$id]=ok; return 0;;
        3) LOGST[$id]=missing; return 1;;
        *) return 1;;
    esac
}

submit() {   # submit ID sbatch-arguments... : sets JOB[ID]. A stalled sbatch is retried once after one poll interval.
    local id=$1 j="" rc tries=0 first; shift
    while :; do
        tries=$((tries + 1)); rc=0
        bounded "$B_SUBMIT" sbatch --parsable "$@" || rc=$?
        if (( rc == 0 )); then j=$(cat "$BFILE"); break; fi
        if (( rc == 124 && tries == 1 )); then
            first=$BPFX
            say "sbatch of $id stalled; one retry after one poll interval"
            nap
            if [ -f "$first.rc" ] && [ "$(cat "$first.rc")" = 0 ] && [ -s "$first.out" ]; then   # the first call has ended meanwhile: no second job
                j=$(cat "$first.out"); say "the stalled sbatch of $id has ended meanwhile: job ${j%%;*}"; break
            fi
            continue
        fi
        j=""; break
    done
    j=${j%%;*}
    JOB[$id]=$j; SUBM[$id]=1
    if [ -z "$j" ]; then
        say "SUBMISSION FAILED for $id (not submitted): sbatch $*"
        ENDT[$id]=$(now); FSTATE[$id]=SUBMIT_FAILED
        return 0
    fi
    if (( DRY )); then echo "$id" > "$OUT/.dry/job_$j"; fi
    say "submitted $id as job $j: sbatch $*"
}

submit_solver() {   # submit_solver ID "formulation and root options" TIME_LIMIT
    local id=$1 opts=$2 tl=$3 wall hms
    OPTS[$id]=$(squeeze $BASE $opts); TLIM[$id]=$tl
    wall=$((tl + WALL_MARGIN))
    hms=$(printf '%02d:%02d:%02d' $((wall / 3600)) $((wall % 3600 / 60)) $((wall % 60)))
    submit "$id" "--time=$hms" $SOLVER_CPUS run_case.sbatch "$INPUT" "$tl" "${OPTS[$id]}"
}

# ---------------------------------------------------------------- states
raw_state() {   # raw_state ID : sets RSTATE to the state of the job, queue first, then accounting; UNKNOWN if it cannot be told (also after a stalled query)
    local j=${JOB[$1]} s="" rc=0
    RSTATE=UNKNOWN
    if [ -z "$j" ] || (( SKIPFS )); then return 0; fi
    bounded_q "$B_SLURM" squeue -h -j "$j" -o %T || rc=$?
    if (( rc == 124 )); then return 0; fi
    if (( rc == 0 )); then s=$(sed -n 1p "$BFILE"); fi
    if [ -n "$s" ]; then RSTATE=$s; return 0; fi
    rc=0
    bounded_q "$B_SLURM" sacct -j "$j" -n -X -P -o State || rc=$?
    if (( rc == 124 )); then return 0; fi
    s=$(sed -n 1p "$BFILE" || true)
    s=${s%% *}   # "CANCELLED by 123" -> CANCELLED
    RSTATE=${s:-UNKNOWN}
}
do_cancel() {   # do_cancel ID : scancel with a deadline; a stalled or failed scancel is retried at the next poll while the job runs
    local id=$1 rc=0
    bounded "$B_SUBMIT" scancel "${JOB[$id]}" || rc=$?
    if (( rc == 0 )); then CANCELPEND[$id]=0
    else CANCELPEND[$id]=1; say "scancel of $id (job ${JOB[$id]}) did not complete (status $rc); retried at the next poll"; fi
}

NODELINE='^[[:space:]]*[H*]?[[:space:]]*[0-9]+[kKmM]?[[:space:]]+[0-9]+[kKmM]?[[:space:]].*[0-9]s$'   # a node line of the Gurobi table, ending with the time
first_node() {   # first_node FILE : the time (s) of the first node line with nodes explored >= 1, empty if none
    awk '
        /^[[:space:]]*[H*]?[[:space:]]*[0-9]+[kKmM]?[[:space:]]+[0-9]+[kKmM]?[[:space:]]/ && $NF ~ /^[0-9]+(\.[0-9]+)?s$/ {
            l = $0; sub(/^[[:space:]]*[H*]?[[:space:]]*/, "", l); split(l, a, " ")
            if (a[1] ~ /[kKmM]$/ || a[1] + 0 >= 1) { t = $NF; sub(/s$/, "", t); print t; exit }
        }' "$1" 2>/dev/null
}

wd_check() {   # the watchdog check at minute 10
    local id=$1 f reason=""   # the node-local copy of the log (getlog) has just been read
    WDDONE[$id]=1
    f=${LF[$id]:-/nonexistent}
    if ! grep -q '^Root relaxation: objective' "$f" 2>/dev/null; then
        reason="no 'Root relaxation: objective' line in the log $((WDMIN / 60)) minutes after the start"
    fi
    if [ -n "$reason" ]; then
        do_cancel "$id"
        WD[$id]=$reason
        decide "watchdog cancels $id (job ${JOB[$id]}) at minute $((WDMIN / 60)): $reason"
        evid_grep 'Root relaxation|Push phase complete|Crossover time' "$f"
    else
        say "watchdog check of $id at minute $((WDMIN / 60)): passed (root LP solved)"
        evid_grep 'Root relaxation: objective|Push phase complete' "$f"
    fi
}

rc_check() {   # the root check at hour 4: cancel the run if it has not left the root
    local id=$1 f t   # the node-local copy of the log (getlog) has just been read
    RCDONE[$id]=1
    f=${LF[$id]:-/nonexistent}
    t=$(first_node "$f")
    if [ -n "$t" ]; then
        RC[$id]=continued
        say "root check of $id at ${RCLABEL}: continues (first node line with nodes explored >= 1 at $t s)"
        evid_grep "$NODELINE" "$f"
    else
        RC[$id]="cancelled at $RCLABEL"
        do_cancel "$id"
        decide "root check cancels $id (job ${JOB[$id]}) at ${RCLABEL}: no node line with nodes explored >= 1 in the log, the run has not left the root"
        evid_grep "$NODELINE" "$f"
    fi
}

wd_due() { [ "${WDDONE[$1]}" = 0 ] && [ -n "${WDBASE[$1]}" ] && (( $(now) - WDBASE[$1] >= WDMIN )); }
rc_due() { [ "${RCDONE[$1]}" = 0 ] && [ -z "${WD[$1]}" ] && (( $(now) - STARTT[$1] >= RCSEC )); }

poll_one() {
    local id=$1 s f
    raw_state "$id"; s=$RSTATE
    case $s in
        PENDING|CONFIGURING|UNKNOWN|SUSPENDED|REQUEUED|RESIZING) return 0;;
        RUNNING|COMPLETING)
            if [ -z "${STARTT[$id]}" ]; then STARTT[$id]=$(now); say "$id (job ${JOB[$id]}) is running"; fi
            if [ "${CANCELPEND[$id]}" = 1 ]; then do_cancel "$id"; fi
            if [ "${KIND[$id]}" = solver ] && (( STAGE[$id] >= 2 )); then
                # the log is read only when a decision is due; a log that cannot be read postpones every decision to the next poll
                if { [ "${WDDONE[$id]}" = 0 ] && [ -z "${WDBASE[$id]}" ]; } || wd_due "$id" || rc_due "$id"; then
                    if ! getlog "$id"; then
                        if [ "${POSTP[$id]}" = 0 ]; then
                            POSTP[$id]=1
                            say "decisions of $id postponed: the log cannot be read (${LOGST[$id]}); retried at the next poll, nothing is cancelled meanwhile"
                        fi
                        return 0
                    fi
                    if [ "${POSTP[$id]}" = 1 ]; then POSTP[$id]=0; say "the log of $id can be read again"; fi
                fi
                f=${LF[$id]:-/nonexistent}
                if [ "${WDDONE[$id]}" = 0 ] && [ -z "${WDBASE[$id]}" ]; then
                    if grep -q 'Starting NoRel heuristic' "$f" 2>/dev/null && ! grep -qE 'NoRel heuristic complete|^Root relaxation: objective' "$f" 2>/dev/null; then
                        if [ "${WDPOST[$id]}" = 0 ]; then
                            WDPOST[$id]=1
                            say "watchdog of $id postponed: the NoRel heuristic is running (no 'NoRel heuristic complete' line yet)"
                        fi
                    else
                        WDBASE[$id]=$(now)
                        if [ "${WDPOST[$id]}" = 1 ]; then say "watchdog clock of $id starts now: the NoRel heuristic has ended"; fi
                    fi
                fi
                if [ "${WDDONE[$id]}" = 0 ] && [ -n "${WDBASE[$id]}" ] && (( $(now) - WDBASE[$id] >= WDMIN )); then
                    wd_check "$id"
                fi
                if [ "${RCDONE[$id]}" = 0 ] && [ -z "${WD[$id]}" ] && (( $(now) - STARTT[$id] >= RCSEC )); then
                    rc_check "$id"
                fi
            fi;;
        *)
            ENDT[$id]=$(now); FSTATE[$id]=${s%% *}
            say "$id (job ${JOB[$id]}) ended with state $s";;
    esac
}

wait_for() {   # wait_for IDS... : returns when every submitted run of the list has ended, or at the deadline
    local ids=("$@") id pending
    while :; do
        pending=0
        for id in "${ids[@]}"; do
            if [ "${SUBM[$id]}" != 1 ] || [ -n "${ENDT[$id]}" ]; then continue; fi
            poll_one "$id"
            if [ -z "${ENDT[$id]}" ]; then pending=1; fi
        done
        heartbeat
        sync_out
        if (( ! pending )); then return 0; fi
        if (( $(now) > DEADLINE )); then
            say "DEADLINE: the master stops waiting after $((DEADLINE_SEC / 3600)) h $((DEADLINE_SEC % 3600 / 60)) min; no further run is submitted"
            DEADLINE_HIT=1
            return 0
        fi
        nap
    done
}

# ---------------------------------------------------------------- parsing of a log
gap_at() {   # gap_at FILE T : gap (in percent) of the last node line whose time is at most T seconds
    awk -v T="$2" '
        /^[[:space:]]*[H*]?[[:space:]]*[0-9]+[kKmM]?[[:space:]]+[0-9]+[kKmM]?[[:space:]]/ && $NF ~ /^[0-9]+(\.[0-9]+)?s$/ {
            t = $NF; sub(/s$/, "", t)
            if (t + 0 <= T) { g = ""; for (i = 1; i < NF; i++) if ($i ~ /^[0-9.]+%$/) g = $i; last = g }
        }
        END { sub(/%/, "", last); print last }' "$1"
}

parse_log() {   # parse_log ID : reads the log (one bounded copy) and fills the fields; returns 1 if the log could not be read (stalled)
    local id=$1 f l g
    ROOTY[$id]=no; ROOTT[$id]=""; NODES[$id]=""; FNODE[$id]=""; BOBJ[$id]=""; BBD[$id]=""; FGAP[$id]=""; G18[$id]=""; G36[$id]=""
    LF[$id]=""; LOGST[$id]=none
    if [ -z "${JOB[$id]}" ] || [ "${KIND[$id]}" = sim ]; then return 0; fi
    if ! getlog "$id" && [ "${LOGST[$id]}" != missing ]; then return 1; fi
    f=${LF[$id]}
    if [ -z "$f" ]; then return 0; fi   # the log does not exist
    l=$(grep -E '^Root relaxation: objective' "$f" | sed -n 1p || true)
    if [ -n "$l" ]; then
        ROOTY[$id]=yes
        ROOTT[$id]=$(sed -E 's/.*iterations, ([0-9.]+) seconds.*/\1/' <<<"$l")
    fi
    NODES[$id]=$(grep -E '^Explored [0-9]+ nodes' "$f" | sed -n 1p | awk '{ print $2 }' || true)
    FNODE[$id]=$(first_node "$f" || true)
    l=$(grep -E '^Best objective' "$f" | tail -n1 || true)
    if [ -n "$l" ]; then
        BOBJ[$id]=$(sed -E 's/^Best objective ([^,]*),.*/\1/' <<<"$l")
        BBD[$id]=$(sed -E 's/.*best bound ([^,]*), gap.*/\1/' <<<"$l")
        g=$(sed -E 's/.*gap ([^ ]*).*/\1/' <<<"$l"); g=${g%\%}
        if isnum "$g"; then FGAP[$id]=$g; fi
    fi
    if [ -n "${TLIM[$id]}" ] && (( TLIM[$id] >= GAP_T1 )); then G18[$id]=$(gap_at "$f" "$GAP_T1"); fi
    if [ -n "${TLIM[$id]}" ] && (( TLIM[$id] >= GAP_T2 )); then G36[$id]=$(gap_at "$f" "$GAP_T2"); fi
}

parse_wait() {   # parse_wait ID : parse_log, repeated at later polls while the log cannot be read; returns 1 at the deadline
    # A screen decision is never taken on a log that could not be read.
    until parse_log "$1"; do
        say "the decision on $1 is postponed: the log cannot be read (${LOGST[$1]}); retried at the next poll"
        if (( $(now) > DEADLINE )); then
            say "DEADLINE: the master stops waiting after $((DEADLINE_SEC / 3600)) h $((DEADLINE_SEC % 3600 / 60)) min; no further run is submitted"
            DEADLINE_HIT=1
            return 1
        fi
        heartbeat; sync_out; nap
    done
}

make_note() {
    local id=$1 f n="" s=${FSTATE[$1]:-}
    if [ "${SUBM[$id]}" != 1 ]; then NOTE="${SKIP[$id]}"; return 0; fi
    if [ "${KIND[$id]}" = sim ]; then
        if [ -z "$s" ]; then raw_state "$id"; s=$RSTATE; fi
        NOTE="simulator job; state $s"; return 0
    fi
    f=${LF[$id]:-/nonexistent}
    if [ -n "${WD[$id]}" ]; then
        n="cancelled by the watchdog: ${WD[$id]}"
    elif [ "${RC[$id]}" != "-" ] && [ "${RC[$id]}" != continued ]; then
        n="cancelled by the root check at ${RCLABEL}: no node line with nodes explored >= 1 in the log"
    elif [ "${LOGST[$id]}" = stalled ]; then
        n="the log could not be read (stalled read)"
    elif [ ! -f "$f" ]; then
        n="no log found"
    elif [ "${ROOTY[$id]}" = no ]; then
        if grep -qE 'Push phase complete|Crossover time' "$f"; then n="root LP not solved: stopped in the root crossover"
        else n="root LP not solved: stopped before the crossover (presolve or barrier)"; fi
    elif [ -z "${NODES[$id]}" ]; then
        n="root LP solved; no 'Explored' line (the run did not finish)"
    elif (( NODES[$id] < 2 )); then
        n="root LP solved, stayed in the root (${NODES[$id]} node)"
    else
        n="left the root, $(commas "${NODES[$id]}") nodes"
    fi
    if [ "${ROOTY[$id]}" = yes ] && { [ "${BOBJ[$id]}" = "-" ] || [ -z "${BOBJ[$id]}" ]; } && [ -z "${WD[$id]}" ]; then n="$n; no incumbent"; fi
    if [ -n "${SCREEN[$id]}" ]; then n="$n; screen ${SCREEN[$id]}"; fi
    if [ -n "$s" ] && [ "$s" != COMPLETED ]; then n="$n; state $s"; fi
    if [ -z "$s" ]; then n="$n; still active when the master ended"; fi
    NOTE=$n
}

# ---------------------------------------------------------------- results
q() { local s=${1//\"/\"\"}; printf '"%s"' "$s"; }
finalize() {
    local id st wdflag
    if [ "${FINALIZED:-0}" = 1 ]; then return 0; fi
    FINALIZED=1
    set +e
    FINAL=1   # a read or a query that stalls now makes the master skip every further read and query
    local csv=$NLD/results.csv md=$NLD/results.md   # written node-locally, copied to $OUT at the end
    echo 'id,kind,job_id,options,time_limit_s,state,root_lp_solved,root_lp_time_s,nodes,first_node_s,best_objective,best_bound,final_gap_pct,gap_1h_pct,gap_4h_pct,root_check,watchdog_cancelled,watchdog_reason,note' > "$csv"
    {
        echo "# Results of the campaign"
        echo
        echo "Input $INPUT. Gaps are in percent. The columns gap 1 h and gap 4 h are the gaps of the last node line with a time at most $GAP_T1 s and $GAP_T2 s. First node is the time of the first node line with nodes explored >= 1."
        echo
        echo '| id | job | options | limit (s) | state | root LP (s) | nodes | first node (s) | best objective | best bound | final gap | gap 1 h | gap 4 h | root check | watchdog | note |'
        echo '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|'
    } > "$md"
    for id in "${ORDER[@]}"; do
        if [ "${SUBM[$id]}" = 1 ]; then
            parse_log "$id"
            st=${FSTATE[$id]}
            if [ -z "$st" ]; then raw_state "$id"; st=$RSTATE; fi
        else
            parse_log "$id"; st="SKIPPED"
        fi
        make_note "$id"
        if [ "${KIND[$id]}" = sim ]; then ROOTY[$id]=""; fi
        if [ -n "${WD[$id]}" ]; then wdflag=yes; else wdflag=no; fi
        {
            q "$id"; printf ','; q "${KIND[$id]}"; printf ','; q "${JOB[$id]}"; printf ','; q "${OPTS[$id]}"; printf ','
            q "${TLIM[$id]}"; printf ','; q "$st"; printf ','; q "${ROOTY[$id]}"; printf ','; q "${ROOTT[$id]}"; printf ','
            q "${NODES[$id]}"; printf ','; q "${FNODE[$id]}"; printf ','; q "${BOBJ[$id]}"; printf ','; q "${BBD[$id]}"; printf ','
            q "${FGAP[$id]}"; printf ','; q "${G18[$id]}"; printf ','; q "${G36[$id]}"; printf ','; q "${RC[$id]}"; printf ','; q "$wdflag"; printf ','; q "${WD[$id]}"; printf ','
            q "$NOTE"; echo
        } >> "$csv"
        printf '| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |\n' \
            "$id" "${JOB[$id]:--}" "$(sed 's/|/\\|/g' <<<"${OPTS[$id]:--}")" "${TLIM[$id]:--}" "$st" \
            "${ROOTT[$id]:--}" "${NODES[$id]:--}" "${FNODE[$id]:--}" "${BOBJ[$id]:--}" "${BBD[$id]:--}" "${FGAP[$id]:--}" \
            "${G18[$id]:--}" "${G36[$id]:--}" "${RC[$id]:--}" "$wdflag" "$(sed 's/|/\\|/g' <<<"$NOTE")" >> "$md"
    done
    say "results written: $OUT/results.csv and $OUT/results.md"
    # final copy: up to FINAL_WAIT s; then the node-local path is printed
    FINAL=0
    local f t0 ok rc done_f=" "
    t0=$(date +%s)
    while :; do
        ok=1
        for f in campaign_log.md results.csv results.md; do
            case $done_f in *" $f "*) continue;; esac
            rc=0; bounded_q "$B_COPY" fs_copy "$NLD/$f" "$OUT/$f" || rc=$?
            if (( rc == 0 )); then done_f="$done_f$f "; else ok=0; fi
        done
        if (( ok )); then return 0; fi
        if (( $(date +%s) - t0 >= FINAL_WAIT )); then break; fi
        sleep 5
    done
    echo "FINAL COPY NOT DONE after $FINAL_WAIT s: the log and the results are in $NLD (campaign_log.md, results.csv, results.md)"
}
trap finalize EXIT

# ---------------------------------------------------------------- start
{
    echo "# Log of the campaign"
    echo
    echo "Decisions are marked DECISION; the lines of the Gurobi logs that support them follow each one."
    echo
} > "$LOGL"
say "campaign start; dry run: $DRY; poll every $POLL s; input $INPUT; watchdog after $WDMIN s, root check after $RCSEC s; node-local storage $NLD; deadlines: reads and queries $B_READ s, sbatch and scancel $B_SUBMIT s, copies $B_COPY s"
if (( SMOKE )); then say "SMOKE TEST: tiny limits (S ${TL_S} s, S5 ${TL_S5} s, stage 2 ${TL_L} s), watchdog after ${WDMIN} s, root check after ${RCSEC} s, force-pass: ${SMOKE_PASS}, output $OUT"; fi
rc=0; bounded_q "$B_COPY" mkdir -p "$OUT" || rc=$?
if (( rc != 0 )); then say "ERROR: the output folder $OUT cannot be created (status $rc); nothing was submitted"; exit 2; fi
sync_out

if (( ! DRY )); then
    for f in "$INPUT" case_runs/week65e_start.npz case_runs/line83e.h5 case_runs/line83e_start.npz run_case.sbatch simulator/euler/run_sim.sbatch solve_case.py; do
        rc=0; bounded_q "$B_READ" test -e "$f" || rc=$?
        if (( rc == 124 )); then say "ERROR: $f could not be checked (the disk stalls); nothing was submitted"; exit 2; fi
        if (( rc != 0 )); then say "ERROR: $f is missing in $PWD; nothing was submitted"; exit 2; fi
    done
fi

# simulator chain, independent of the solver runs
for l in $LINES; do
    OPTS[E$l]="energy $l $SIMTAG"
    submit E$l --cpus-per-task=2 simulator/euler/run_sim.sbatch energy "$l" $SIMTAG
    OPTS[D$l]="damage $l $SIMTAG"
    if [ -n "${JOB[E$l]}" ]; then
        submit D$l --cpus-per-task=2 "--dependency=afterok:${JOB[E$l]}" --kill-on-invalid-dep=yes simulator/euler/run_sim.sbatch damage "$l" $SIMTAG
    else
        SKIP[D$l]="skipped: the energy job of line $l was not submitted"
    fi
done
DEPS=""
for l in $LINES; do if [ -n "${JOB[D$l]}" ]; then DEPS="$DEPS:${JOB[D$l]}"; fi; done
if [ -n "$DEPS" ]; then
    if (( SMOKE )); then
        SKIP[VW]="skipped: smoke test, one validation only"
    else
        OPTS[VW]="validate - --schedule case_runs/week65e_start.npz --instance case_runs/week65e.h5 --runs $VRUNS $SIMTAG"
        submit VW "--dependency=afterany$DEPS" --kill-on-invalid-dep=yes simulator/euler/run_sim.sbatch validate - \
            --schedule case_runs/week65e_start.npz --instance case_runs/week65e.h5 --runs $VRUNS $SIMTAG
    fi
    OPTS[VL]="validate - --schedule case_runs/line83e_start.npz --instance case_runs/line83e.h5 --runs $VRUNS $SIMTAG"
    submit VL "--dependency=afterany$DEPS" --kill-on-invalid-dep=yes simulator/euler/run_sim.sbatch validate - \
        --schedule case_runs/line83e_start.npz --instance case_runs/line83e.h5 --runs $VRUNS $SIMTAG
else
    SKIP[VW]="skipped: no damage job was submitted"; SKIP[VL]="skipped: no damage job was submitted"
fi

# ---------------------------------------------------------------- stage 1
decide "stage 1: submit the five screens S1 (F1+Roff), S2 (F1+Rdef), S3 (F1+Rfast), S4 (F0+Roff) of $TL_S s and S5 (F2+Roff) of $TL_S5 s"
submit_solver S1 "$F1 $ROFF" $TL_S
submit_solver S2 "$F1 $RDEF" $TL_S
submit_solver S3 "$F1 $RFAST" $TL_S
submit_solver S4 "$F0 $ROFF" $TL_S
submit_solver S5 "$F2 $ROFF" $TL_S5
wait_for S1 S2 S3 S4 S5

if (( DEADLINE_HIT )); then exit 0; fi
for id in S1 S2 S3 S4 S5; do
    if [ "${SUBM[$id]}" != 1 ]; then continue; fi
    if ! parse_wait "$id"; then exit 0; fi
    if [ "${ROOTY[$id]}" = yes ]; then PASS[$id]=1; SCREEN[$id]=PASSED; else SCREEN[$id]=FAILED; fi
    if (( SMOKE_PASS )) && [ "$id" != S4 ] && [ "${PASS[$id]}" != 1 ]; then
        PASS[$id]=1; SCREEN[$id]="FAILED, forced to PASSED by --smoke-force-pass"
    fi
    decide "screen $id ${SCREEN[$id]} (root LP solved: ${ROOTY[$id]}; nodes explored: ${NODES[$id]:-none})"
    evid_grep '^Root relaxation|^Explored' "${LF[$id]:-/nonexistent}"
done

# ---------------------------------------------------------------- stage 2
decide "stage 2: every run has the limit $TL_L s; L1 = F1 + Rdef if S2 passed, else F1 + Rfast if S3 passed; L1b = F1 + Roff, L2 = L1b + O5a, L3 = L1b + O5b if S1 passed; L4 = F2 + Roff if S5 passed; L5 = F0 + Roff if S4 passed"
if (( PASS[S2] )); then
    decide "L1 (F1 + Rdef) is submitted: S2 passed"
    submit_solver L1 "$F1 $RDEF" $TL_L
elif (( PASS[S3] )); then
    decide "L1 (F1 + Rfast) is submitted: S2 did not pass, S3 passed"
    submit_solver L1 "$F1 $RFAST" $TL_L
else
    decide "L1 is skipped: neither S2 nor S3 passed"
    SKIP[L1]="skipped: neither S2 nor S3 passed"
fi
if (( PASS[S1] )); then
    decide "L1b (F1 + Roff), L2 (L1b + O5a) and L3 (L1b + O5b) are submitted: S1 passed"
    submit_solver L1b "$F1 $ROFF" $TL_L
    submit_solver L2 "$F1 $ROFF $O5A" $TL_L
    submit_solver L3 "$F1 $ROFF $O5B" $TL_L
else
    decide "L1b, L2 and L3 are skipped: S1 did not pass"
    SKIP[L1b]="skipped: S1 did not pass"; SKIP[L2]="skipped: S1 did not pass"; SKIP[L3]="skipped: S1 did not pass"
fi
if (( PASS[S5] )); then
    decide "L4 (F2 + Roff) is submitted: S5 passed"
    submit_solver L4 "$F2 $ROFF" $TL_L
else
    decide "L4 is skipped: S5 did not pass"
    SKIP[L4]="skipped: S5 did not pass"
fi
if (( PASS[S4] )); then
    decide "L5 (F0 + Roff) is submitted: S4 passed"
    submit_solver L5 "$F0 $ROFF" $TL_L
else
    decide "L5 is skipped: S4 did not pass"
    SKIP[L5]="skipped: S4 did not pass"
fi
NSUB=0
for id in L1 L1b L2 L3 L4 L5; do if [ "${SUBM[$id]}" = 1 ]; then NSUB=$((NSUB + 1)); fi; done
if (( NSUB == 0 )); then
    decide "no stage-2 run is submitted: no screen of S1-S5 passed; the master goes to the end"
fi
wait_for L1 L1b L2 L3 L4 L5
if (( DEADLINE_HIT )); then exit 0; fi

# ---------------------------------------------------------------- the simulator chain
wait_for "${ORDER[@]}"
for id in "${ORDER[@]}"; do
    if [ "${KIND[$id]}" = sim ] && [ "${SUBM[$id]}" = 1 ]; then say "simulator job $id = ${JOB[$id]}: ${FSTATE[$id]:-not ended}"; fi
done
say "campaign end"

#!/bin/bash
# Test of campaign.sh in its dry-run mode, on synthetic Gurobi logs built from two real logs in testdata/:
#   case_24495769.out  a run that left the root and explored 2465 nodes (lines 1-415: header and root LP; lines 417-428: root
#                      node lines with 0 nodes explored; line 429: the first node line with 1 node, at 13681 s)
#   case_24866828.out  a run that stopped in the root crossover ("Root relaxation: time limit")
# Usage: bash test_campaign.sh [WORKDIR]      (default: a new temporary folder)
# Cases: T1 all screens pass and L1, L1b, L2-L5 run; T2 no screen passes and no stage-2 run is submitted; T3 S5 fails in the root crossover;
#        T4 the watchdog cancels two runs (no root LP); T5 a screen with a root LP and one node passes, only S3 of S2 and S3 passes (Rfast);
#        T6 smoke mode with --smoke-force-pass; T7 a run with a root LP and a last push phase with Pinf 9.8643712e+05 is not cancelled
#        by the watchdog, but by the root check at hour 4; T8 the root check at hour 4 (left the root: continues, not left: cancelled);
#        T9 the watchdog is postponed while the NoRel heuristic runs; T10 smoke mode submits L1, L1b, L2-L5 with 240 s and no X1;
#        T11 reads of the log of L1 stall (a stub that sleeps longer than the 4 s deadline of the dry run) until the virtual clock
#        reaches 300 s: the master logs "stalled", postpones the watchdog, and cancels L1 correctly at a later poll;
#        T12 copies of the log to the output folder stall until the virtual clock reaches 100 s: the master keeps polling and
#        the copy succeeds at a later poll.
# The dry run keeps its log and results in a node-local temporary folder (TMPDIR) and copies them to the output folder.

set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
WORK=${1:-$(mktemp -d)}
mkdir -p "$WORK"
A=$HERE/testdata/case_24495769.out
B=$HERE/testdata/case_24866828.out
FAILS=0

# ---------------------------------------------------------------- builders of synthetic logs
node_line() {   # node_line TIME GAP NODES
    awk -v t="$1" -v g="$2" -v n="$3" 'BEGIN { bd = 3116.01331; inc = bd / (1 - g / 100);
        printf "%7d %7d %11.5f %5d %6d %11.5f %11.5f %5.1f%% %5d %5ds\n", n, n + 80, bd, 20, 7800, inc, bd, g, 190, t }'
}
good_log() {   # good_log FILE GAP1800 GAP3600 GAPFINAL : left the root, incumbent, gaps at the given times
    local f=$1 g18=$2 g36=$3 gf=$4 mid
    mid=$(awk -v a="$g18" -v b="$g36" 'BEGIN { print (a + b) / 2 }')
    {
        sed -n 1,415p "$A"
        node_line 900 "$(awk -v a="$g18" 'BEGIN { print a + 3 }')" 300
        node_line 1800 "$g18" 900
        node_line 1850 "$mid" 950
        node_line 3600 "$g36" 2000
        node_line 3650 "$gf" 2050
        echo
        echo "Explored 2100 nodes (1429843 simplex iterations) in 3600.21 seconds (9334.94 work units)"
        echo "Thread count was 32 (of 128 available processors)"
        echo
        echo "Time limit reached"
        awk -v g="$gf" 'BEGIN { bd = 3116.01331; printf "Best objective %.12e, best bound %.12e, gap %.4f%%\n", bd / (1 - g / 100), bd, g }'
        echo "END Sun Dec 14 11:00:00 PM CET 2026 exit=0"
    } > "$f"
}
screen_pass() {   # root LP solved, 523 nodes, no incumbent
    { sed -n 1,415p "$A"
      echo "Explored 523 nodes (60000 simplex iterations) in 300.1 seconds (100.0 work units)"
      echo "Best objective -, best bound 3.116013311495e+03, gap -"
      echo "END Sun Dec 14 10:00:00 PM CET 2026 exit=0"; } > "$1"
}
screen_stay() {   # root LP solved, one node: the screen passes (the node count is only reported)
    { sed -n 1,415p "$A"
      echo "Explored 1 nodes (60000 simplex iterations) in 300.1 seconds (100.0 work units)"
      echo "Best objective -, best bound 2.473079e+03, gap -"
      echo "END Sun Dec 14 10:00:00 PM CET 2026 exit=0"; } > "$1"
}
screen_crossover() { cp "$B" "$1"; }   # the real log of a run that failed in the root crossover: the screen fails
smoke_log() {   # smoke_log FILE : left the root, node lines at 50 s and 110 s, gaps 5.0 and 4.6, final 4.5
    { sed -n 1,415p "$A"
      node_line 50 5.0 300
      node_line 110 4.6 900
      echo "Explored 900 nodes (100000 simplex iterations) in 120.1 seconds (100.0 work units)"
      echo "Best objective 3.263000000000e+03, best bound 3.116013311495e+03, gap 4.5000%"
      echo "END Sun Dec 14 10:00:00 PM CET 2026 exit=0"; } > "$1"
}
wd_noroot() { sed -n 1,180p "$B" > "$1"; }   # still in the barrier and the crossover, no END line
wd_pinf() { sed -n 1,180p "$B" | sed 's/Pinf 1.3958674e+01/Pinf 2.5000000e+04/' > "$1"; }   # no root LP, last push phase Pinf 2.5e+04
wd_rootbigpinf() { sed -n 1,415p "$A" | sed 's/Pinf 2.3225207e-01/Pinf 9.8643712e+05/' > "$1"; }   # root LP solved, last push phase Pinf 9.8643712e+05, no END line, no node line
root_only() { sed -n 1,428p "$A" > "$1"; }   # root LP solved, only root node lines (0 nodes explored), no END line
end_line() { echo "END Sun Dec 14 11:00:00 PM CET 2026 exit=0"; }

# ---------------------------------------------------------------- helpers
run_case() {   # run_case NAME [campaign.sh options] : runs the dry run on $WORK/NAME/logs
    local d=$WORK/$1
    bash "$HERE/campaign.sh" --dry-run --logs "$d/logs" --out "$d/out" "${@:2}" > "$d/stdout.txt" 2> "$d/stderr.txt" || { echo "campaign.sh FAILED in $1"; tail -n 20 "$d/stderr.txt"; FAILS=$((FAILS + 1)); }
}
row() { grep "^\"$2\"," "$WORK/$1/out/results.csv" || true; }
expect() {   # expect CASE ID PATTERN DESCRIPTION : the row of ID matches PATTERN
    if row "$1" "$2" | grep -qE "$3"; then echo "  ok    $4"; else echo "  FAIL  $4"; echo "        row: $(row "$1" "$2")"; FAILS=$((FAILS + 1)); fi
}
expect_not() {
    if row "$1" "$2" | grep -qE "$3"; then echo "  FAIL  $4"; echo "        row: $(row "$1" "$2")"; FAILS=$((FAILS + 1)); else echo "  ok    $4"; fi
}
check() {   # check DESCRIPTION COMMAND... : ok if the command succeeds
    local desc=$1; shift
    if "$@"; then echo "  ok    $desc"; else echo "  FAIL  $desc"; FAILS=$((FAILS + 1)); fi
}
logsay() { grep -qF -- "$2" "$WORK/$1/out/campaign_log.md"; }
errsay() { grep -qE -- "$2" "$WORK/$1/stderr.txt"; }
show() {   # show CASE : the decisions and the table of results
    local d=$WORK/$1/out
    echo "--- decisions of $1"
    grep -E 'DECISION|watchdog|root check' "$d/campaign_log.md" | grep -E '^- ' | sed -E 's/^- \*\*([^*]*)\*\* /\1  /' | cut -c1-260
    echo "--- rows of $1 (id, job, state, root LP, nodes, first node, final gap, gap 1 h, gap 4 h, root check, watchdog, note)"
    awk -F'","' 'NR > 1 && $2 == "solver" { gsub(/^"/, "", $1); printf "  %-3s job %-5s %-10s root=%-3s nodes=%-5s first=%-6s gap=%-7s g1h=%-7s g4h=%-7s rc=%-22s wd=%-3s %s\n", $1, $3, $6, $7, $9, $10, $13, $14, $15, $16, $17, $19 }' "$d/results.csv" | sed 's/"$//'
}
new_case() { rm -rf "${WORK:?}/$1"; mkdir -p "$WORK/$1/logs"; }
no_x1() {   # no_x1 CASE : there is no X1 row and no X1 run
    if [ -z "$(row "$1" X1)" ] && ! grep -q 'X1' "$WORK/$1/stderr.txt"; then echo "  ok    no X1 row, no X1 submission"; else echo "  FAIL  X1 still present"; FAILS=$((FAILS + 1)); fi
}

# ---------------------------------------------------------------- T1: everything passes
echo "=== T1: all screens pass; L1, L1b, L2, L3, L4, L5 run with 28800 s; no X1"
new_case T1; d=$WORK/T1/logs
for s in S1 S2 S3 S4 S5; do screen_pass "$d/$s.out"; done
good_log "$d/L1.out" 14 12 11.5
good_log "$d/L1b.out" 13 11 10.5
good_log "$d/L2.out" 10.5 8 7.5
good_log "$d/L3.out" 11 9 8.8
good_log "$d/L4.out" 16 15 14.9
good_log "$d/L5.out" 21 20 19.9
run_case T1; show T1
expect T1 L1 'COMPLETED' "L1 ran"
expect_not T1 L1 'gurobi-param' "L1 = F1 + Rdef (S2 passed): no gurobi-param"
expect T1 L1 'relaxation-rows --v3-form drop' "L1 has F1"
expect T1 L1b 'Cuts=0.*COMPLETED' "L1b = F1 + Roff"
expect T1 L2 'Cuts=0.*branch-priority' "L2 = L1b + O5a"
expect T1 L3 'Cuts=0.*partition-place 6' "L3 = L1b + O5b"
expect T1 L4 'COMPLETED.*"yes"' "L4 ran (S5 passed)"
expect T1 L5 'COMPLETED' "L5 ran (S4 passed)"
for s in L1 L1b L2 L3 L4 L5; do expect T1 $s '"28800"' "$s limit 28800 s"; done
expect T1 L2 '"2100","900"' "L2 nodes and first node (s)"
expect T1 L2 '"8.0","7.5","-"' "L2 gap 1 h and gap 4 h read from the node lines, root check -"
check "Slurm time 08:30:00 for a stage-2 run" errsay T1 'sbatch --parsable --time=08:30:00 run_case.sbatch case_runs/week65e.h5 28800 '
check "BASE (the start) in L1" errsay T1 'week65e.h5 28800 --start case_runs/week65e_start.npz --relaxation-rows --v3-form drop -> job'
no_x1 T1

# ---------------------------------------------------------------- T2: no screen passes
echo "=== T2: no screen passes; no stage-2 run is submitted; the master goes to the end"
new_case T2; d=$WORK/T2/logs
for s in S1 S2 S3 S4 S5; do screen_crossover "$d/$s.out"; done
run_case T2; show T2
for s in L1 L1b L2 L3 L4 L5; do expect T2 $s 'SKIPPED' "$s skipped"; done
expect T2 L1 'skipped: neither S2 nor S3 passed' "L1 reason"
expect T2 L2 'skipped: S1 did not pass' "L2 reason"
expect T2 L4 'skipped: S5 did not pass' "L4 reason"
expect T2 L5 'skipped: S4 did not pass' "L5 reason"
expect T2 S1 'stopped in the root crossover' "S1 note names the crossover"
check "no stage-2 submission is logged" logsay T2 'no stage-2 run is submitted'
check "the campaign ends" logsay T2 'campaign end'
no_x1 T2

# ---------------------------------------------------------------- T3: S5 fails in the root crossover
echo "=== T3: S5 fails in the root crossover; L4 is skipped"
new_case T3; d=$WORK/T3/logs
for s in S1 S2 S3 S4; do screen_pass "$d/$s.out"; done
screen_crossover "$d/S5.out"
good_log "$d/L1.out" 14 12 11.5
good_log "$d/L1b.out" 13 11 10.5
good_log "$d/L2.out" 10.5 8 7.5
good_log "$d/L3.out" 11 9 8.8
good_log "$d/L5.out" 21 20 19.9
run_case T3; show T3
expect T3 S5 'stopped in the root crossover.*screen FAILED' "S5 failed in the crossover"
expect T3 L4 'SKIPPED.*S5 did not pass' "L4 skipped"
expect T3 L5 'COMPLETED' "L5 ran"
expect T3 L2 'COMPLETED' "L2 ran"

# ---------------------------------------------------------------- T4: the watchdog
echo "=== T4: the watchdog cancels L2 (no root LP) and L3 (Pinf above 1e3) at minute 10"
new_case T4; d=$WORK/T4/logs
for s in S1 S2 S3 S4 S5; do screen_pass "$d/$s.out"; done
good_log "$d/L1.out" 5.4 5.1 5.0
good_log "$d/L1b.out" 6.4 6.1 6.0
wd_noroot "$d/L2.out"; wd_pinf "$d/L3.out"
good_log "$d/L4.out" 16 15 14.9
good_log "$d/L5.out" 21 20 19.9
run_case T4; show T4
expect T4 L2 'CANCELLED.*"yes".*no .Root relaxation: objective' "L2 cancelled, reason: no root relaxation"
expect T4 L3 'CANCELLED.*"yes".*no .Root relaxation: objective' "L3 cancelled, reason: no root relaxation (its Pinf is no reason)"
check "L3 evidence shows the last push phase line" grep -q 'Pinf 2.5000000e+04' "$WORK/T4/out/campaign_log.md"
check "L2 cancelled at T+00600s" grep -q 'T+00600s\*\* DECISION: watchdog cancels L2' "$WORK/T4/out/campaign_log.md"
expect T4 L1 '"no"' "L1 not cancelled"
check "scancel stub was called twice" test "$(grep -c scancel "$WORK/T4/stderr.txt")" = 2

# ---------------------------------------------------------------- T5: S1 stays in the root (passes), S2 fails, S3 passes, S4 and S5 fail
echo "=== T5: S1 has a root LP and 1 node (passes); only S3 of S2 and S3 passes (Rfast); L4 and L5 skipped"
new_case T5; d=$WORK/T5/logs
screen_stay "$d/S1.out"; screen_crossover "$d/S2.out"; screen_pass "$d/S3.out"; screen_crossover "$d/S4.out"; screen_crossover "$d/S5.out"
good_log "$d/L1.out" 9 8.8 8.7
good_log "$d/L1b.out" 8 7.8 7.7
good_log "$d/L2.out" 6.4 6.0 5.9
good_log "$d/L3.out" 7 6.9 6.8
run_case T5; show T5
expect T5 S1 'stayed in the root.*screen PASSED' "S1 passes with one node (the node count is not a condition)"
expect T5 L1 'fast' "L1 = F1 + Rfast"
expect_not T5 L1 'Cuts=0' "L1 has no Roff"
expect T5 L1b 'Cuts=0' "L1b = F1 + Roff"
expect T5 L3 'Cuts=0.*partition-place 6' "L3 = L1b + O5b"
expect T5 L4 'SKIPPED' "L4 skipped"
expect T5 L5 'SKIPPED' "L5 skipped"

# ---------------------------------------------------------------- T6: smoke mode with the force switch
echo "=== T6: --smoke --smoke-force-pass: tiny limits, forced screens, line 99 only"
new_case T6; d=$WORK/T6/logs
for s in S1 S2 S3 S4 S5; do screen_crossover "$d/$s.out"; done
for s in L1 L1b L2 L3 L4 L5; do smoke_log "$d/$s.out"; done
run_case T6 --smoke --smoke-force-pass; show T6
expect T6 S1 'screen FAILED, forced to PASSED' "S1 forced to passed"
expect T6 S5 'screen FAILED, forced to PASSED' "S5 forced to passed"
expect T6 S4 'screen FAILED' "S4 keeps its own result"
for s in L1 L1b L2 L3 L4; do expect T6 $s 'COMPLETED' "$s ran"; done
expect T6 L5 'SKIPPED.*S4 did not pass' "L5 skipped (S4 is not forced)"
expect T6 S1 '"60"' "S1 limit 60 s"
expect T6 S5 '"90"' "S5 limit 90 s"
expect T6 L1 '"240"' "L1 limit 240 s"
expect T6 L2 '"5.0","4.6"' "L2 gaps at 60 s and 120 s read from the node lines"
S=$WORK/T6/stderr.txt
check "S1 sbatch: 8 cpus, time 11 min" errsay T6 'sbatch --parsable --time=00:11:00 --cpus-per-task=8 run_case.sbatch case_runs/week65e.h5 60 '
check "L1 sbatch: 8 cpus, 240 s, time 14 min" errsay T6 'sbatch --parsable --time=00:14:00 --cpus-per-task=8 run_case.sbatch case_runs/week65e.h5 240 '
check "simulator: line 99 only, tag smoke" bash -c "grep -q 'run_sim.sbatch energy 99 --tag smoke --set n_seeds=1' '$S' && ! grep -q 'run_sim.sbatch energy 31' '$S'"
check "one validation (line 83, 10 runs)" bash -c "grep -q 'validate - --schedule case_runs/line83e_start.npz --instance case_runs/line83e.h5 --runs 10 --tag smoke --set n_seeds=1' '$S' && ! grep -q 'week65e_start.npz --instance' '$S'"
no_x1 T6
if bash "$HERE/campaign.sh" --dry-run --logs "$WORK/T6/logs" --out "$WORK/T6/out_bad" --smoke-force-pass > /dev/null 2>&1; then echo "  FAIL  force switch without --smoke accepted"; FAILS=$((FAILS + 1)); else echo "  ok    force switch without --smoke refused"; fi
if bash "$HERE/campaign.sh" --dry-run --logs "$WORK/T6/logs" --out "$WORK/T6/out_bad" --smoke --smoke-force-x1 > /dev/null 2>&1; then echo "  FAIL  --smoke-force-x1 accepted"; FAILS=$((FAILS + 1)); else echo "  ok    --smoke-force-x1 refused as unknown"; fi

# ---------------------------------------------------------------- T7: a large Pinf in the last push phase does not cancel a run with a root LP
echo "=== T7: L1 has a root LP and a last push phase with Pinf 9.8643712e+05; the watchdog does not cancel it; the root check at hour 4 does (no node)"
new_case T7; d=$WORK/T7/logs
for s in S1 S2 S3 S4 S5; do screen_pass "$d/$s.out"; done
wd_rootbigpinf "$d/L1.out"
good_log "$d/L1b.out" 12 10 9.5
good_log "$d/L2.out" 10.5 8 7.5
good_log "$d/L3.out" 11 9 8.8
good_log "$d/L4.out" 16 15 14.9
good_log "$d/L5.out" 21 20 19.9
run_case T7 --poll 300; show T7
check "L1 watchdog check passed" logsay T7 'watchdog check of L1 at minute 10: passed (root LP solved)'
check "the evidence shows the large Pinf" logsay T7 'Pinf 9.8643712e+05'
check "the watchdog cancelled no run" bash -c "! grep -q 'watchdog cancels' '$WORK/T7/out/campaign_log.md'"
expect T7 L1 '"no","",' "L1 not flagged as watchdog-cancelled"
expect T7 L1 '"cancelled at hour 4"' "L1 cancelled by the root check at hour 4"
check "one scancel (the root check)" test "$(grep -c scancel "$WORK/T7/stderr.txt")" = 1

# ---------------------------------------------------------------- T8: the root check at hour 4
echo "=== T8: root check at hour 4: L1, L2, L3 left the root (continue); L1b and L4 did not (cancelled); L5 ends early"
new_case T8; d=$WORK/T8/logs
for s in S1 S2 S3 S4 S5; do screen_pass "$d/$s.out"; done
sed -n 1,429p "$A" > "$d/L1.out"                                                       # first node line "     1     4 ..." at 13681 s
{ sed -n 1,428p "$A"; sed -n 429p "$A" | sed 's/^     1     4/H    3     8/'; } > "$d/L2.out"   # node line with the prefix H
{ sed -n 1,428p "$A"; sed -n 429p "$A" | sed 's/^     1     4/*   12     8/'; } > "$d/L3.out" # node line with the prefix *
root_only "$d/L1b.out"                                                                 # only root node lines (first column 0)
{ sed -n 1,428p "$A"; echo "H    0     0                    3300.00000 3116.01331  5.6%     -  13000s"; } > "$d/L4.out"   # heuristic line, 0 nodes
good_log "$d/L5.out" 21 20 19.9
for s in L1 L2 L3; do end_line > "$d/$s.out.after_15000"; done
run_case T8 --poll 300; show T8
for s in L1 L2 L3; do expect T8 $s '"continued"' "$s continues after the root check"; done
expect T8 L1 '"13681"' "L1 first node at 13681 s"
expect T8 L2 '"13681"' "L2 (line with H) first node at 13681 s"
expect T8 L3 '"13681"' "L3 (line with *) first node at 13681 s"
for s in L1 L2 L3; do expect T8 $s 'COMPLETED' "$s ran to its end"; done
expect T8 L1b 'CANCELLED.*"cancelled at hour 4"' "L1b (root only) cancelled at hour 4"
expect T8 L4 'CANCELLED.*"cancelled at hour 4"' "L4 (heuristic line with 0 nodes) cancelled at hour 4"
expect T8 L1b '"yes","[0-9.]*","","' "L1b has no first node (empty)"
expect T8 L5 '"-","no"' "L5 ended before hour 4: root check -"
check "L1b cancelled at T+14400s" grep -q 'T+14400s\*\* DECISION: root check cancels L1b' "$WORK/T8/out/campaign_log.md"
check "L1b evidence shows the last node line" grep -q '4112s' "$WORK/T8/out/campaign_log.md"
check "no watchdog cancellation" bash -c "! grep -q 'watchdog cancels' '$WORK/T8/out/campaign_log.md'"
check "two scancel calls" test "$(grep -c scancel "$WORK/T8/stderr.txt")" = 2
check "results.md has the new columns" grep -q '| gap 1 h | gap 4 h | root check |' "$WORK/T8/out/results.md"

# ---------------------------------------------------------------- T9: the watchdog is postponed while the NoRel heuristic runs
echo "=== T9: Starting NoRel heuristic without the end line at minute 10: no check; the check comes 10 minutes after the end line"
new_case T9; d=$WORK/T9/logs
for s in S1 S2 S3 S4 S5; do screen_pass "$d/$s.out"; done
sed -n 1,306p "$A" > "$d/L1.out"; sed -n 307p "$A" > "$d/L1.out.after_01200"; sed -n 308,415p "$A" > "$d/L1.out.after_01500"   # heuristic ends at 1200, root LP at 1500: passes at 1800
node_line 3000 5.0 300 > "$d/L1.out.after_03000"; end_line > "$d/L1.out.after_15000"
sed -n 1,306p "$A" > "$d/L1b.out"; sed -n 307p "$A" > "$d/L1b.out.after_01200"                                                    # no root LP after the heuristic: cancelled at 1800
good_log "$d/L2.out" 10.5 8 7.5
good_log "$d/L3.out" 11 9 8.8
good_log "$d/L4.out" 16 15 14.9
good_log "$d/L5.out" 21 20 19.9
run_case T9 --poll 300; show T9
check "L1 watchdog postponed (logged)" logsay T9 'watchdog of L1 postponed'
check "L1 clock starts at T+01200s" grep -q 'T+01200s\*\* watchdog clock of L1 starts now' "$WORK/T9/out/campaign_log.md"
check "L1 not cancelled at minute 10 (T+00600s)" bash -c "! grep -q 'T+00600s.*cancels' '$WORK/T9/out/campaign_log.md'"
check "L1 watchdog check passed at T+01800s" grep -q 'T+01800s\*\* watchdog check of L1 at minute 10: passed' "$WORK/T9/out/campaign_log.md"
check "L1b cancelled by the watchdog at T+01800s" grep -q 'T+01800s\*\* DECISION: watchdog cancels L1b' "$WORK/T9/out/campaign_log.md"
expect T9 L1 'COMPLETED.*"continued"' "L1 ran on and left the root before the root check"
expect T9 L1b 'CANCELLED.*"yes"' "L1b cancelled by the watchdog"

# ---------------------------------------------------------------- T10: smoke mode submits L1, L1b, L2, L3, L4, L5 with 240 s and no X1
echo "=== T10: --smoke --smoke-force-pass with all screens passing: L1, L1b, L2, L3, L4, L5 with 240 s; no X1"
new_case T10; d=$WORK/T10/logs
for s in S1 S2 S3 S4 S5; do screen_pass "$d/$s.out"; done
for s in L1 L1b L2 L3 L4 L5; do smoke_log "$d/$s.out"; done
run_case T10 --smoke --smoke-force-pass; show T10
for s in L1 L1b L2 L3 L4 L5; do expect T10 $s 'COMPLETED' "$s ran"; expect T10 $s '"240"' "$s limit 240 s"; done
check "six stage-2 sbatch lines with limit 240 s and 14 min" test "$(grep -c 'sbatch --parsable --time=00:14:00 --cpus-per-task=8 run_case.sbatch case_runs/week65e.h5 240 ' "$WORK/T10/stderr.txt")" = 6
no_x1 T10

# ---------------------------------------------------------------- T11: reads of a solver log stall
echo "=== T11: the reads of the log of L1 stall until T+300s: stalled, postponed, then the watchdog decides correctly (cancels L1 at T+00960s)"
new_case T11; d=$WORK/T11/logs
for s in S1 S2 S3 S4 S5; do screen_pass "$d/$s.out"; done
wd_noroot "$d/L1.out"; echo 300 > "$d/L1.stall_until"
good_log "$d/L1b.out" 13 11 10.5
good_log "$d/L2.out" 10.5 8 7.5
good_log "$d/L3.out" 11 9 8.8
good_log "$d/L4.out" 16 15 14.9
good_log "$d/L5.out" 21 20 19.9
run_case T11; show T11
check "a stalled command is logged" logsay T11 'stalled after 4 s'
check "the decisions of L1 are postponed (logged)" logsay T11 'decisions of L1 postponed'
check "the log of L1 can be read again" logsay T11 'the log of L1 can be read again'
check "exactly one cancellation of L1, none while the log could not be read" test "$(grep -c 'DECISION: watchdog cancels L1' "$WORK/T11/out/campaign_log.md")" = 1
check "L1 cancelled by the watchdog at T+00960s (clock started at the first poll with a readable log, T+00360s)" grep -q 'T+00960s\*\* DECISION: watchdog cancels L1' "$WORK/T11/out/campaign_log.md"
expect T11 L1 'CANCELLED.*"yes".*no .Root relaxation: objective' "L1 cancelled, reason: no root relaxation"
check "one scancel" test "$(grep -c scancel "$WORK/T11/stderr.txt")" = 1
expect T11 L1b 'COMPLETED' "L1b ran"

# ---------------------------------------------------------------- T12: copies of the log stall
echo "=== T12: the copies of the log to the output folder stall until T+100s: the master keeps polling, a later copy succeeds"
new_case T12; d=$WORK/T12/logs
for s in S1 S2 S3 S4 S5; do screen_pass "$d/$s.out"; done
good_log "$d/L1.out" 14 12 11.5; sed '$d' "$d/L1.out" > "$d/L1.out.tmp"; mv "$d/L1.out.tmp" "$d/L1.out"; end_line > "$d/L1.out.after_00500"   # L1 ends at T+500s
good_log "$d/L1b.out" 13 11 10.5
good_log "$d/L2.out" 10.5 8 7.5
good_log "$d/L3.out" 11 9 8.8
good_log "$d/L4.out" 16 15 14.9
good_log "$d/L5.out" 21 20 19.9
echo 100 > "$d/copy.stall_until"
run_case T12; show T12
C=$WORK/T12/out/.dry/copies.txt
check "a copy of the log stalled at T+0" grep -qE '^0 stall campaign_log.md' "$C"
check "a copy of the log succeeded at a later poll (clock above 100 s)" grep -qE '^[1-9][0-9]+ ok campaign_log.md' "$C"
check "the stalled copy is logged" logsay T12 'stalled after 4 s: fs_copy'
check "the master kept polling: L1 end seen at T+00600s" grep -qE 'T\+00600s\*\* L1 \(job [0-9]+\) ended with state COMPLETED' "$WORK/T12/out/campaign_log.md"
expect T12 L1 'COMPLETED' "L1 ran to its end"
check "the final log is complete" logsay T12 'campaign end'
check "the final results exist in the output folder" test -s "$WORK/T12/out/results.csv"

# ---------------------------------------------------------------- simulator chain (any case)
echo "=== simulator chain (T1)"
grep -c 'submitted [ED][0-9]* as job' "$WORK/T1/out/campaign_log.md" | sed 's/^/  energy+damage jobs submitted: /'
grep -E 'submitted (VW|VL) ' "$WORK/T1/out/campaign_log.md" | cut -c1-330 | sed 's/^/  /'
expect T1 D31 'COMPLETED' "damage job state recorded"
expect T1 VL 'COMPLETED' "validate job state recorded"

echo
if (( FAILS )); then echo "TEST FAILED: $FAILS failed checks (work folder $WORK)"; exit 1; fi
echo "ALL CHECKS PASSED (work folder $WORK)"

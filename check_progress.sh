#!/bin/bash
# Shows how far the main study is.   Use:   bash check_progress.sh
# (You can also just open PROGRESS.txt and ERRORS.txt in VS Code: they update themselves.)
cd "$(dirname "$0")" || exit 1

echo "== Your jobs (PENDING = waiting for a free GPU, RUNNING = working) =="
jobs=$(squeue -u "$USER" -h -o "%.16i %.22j %.9T %.10M  %R" | grep "bias_")
if [ -z "$jobs" ]; then
    echo "   none: everything has finished, or nothing was started"
else
    printf "%16s %22s %9s %10s  %s\n" JOBID NAME STATE TIME "REASON/NODE"
    echo "$jobs"
fi

echo; echo "== Models (step 2) =="
found=0
for f in results/models/M?.json; do
    [ -f "$f" ] || continue
    found=1
    python3 - "$f" <<'PY' 2>/dev/null || echo "   $f"
import json, sys
m = json.load(open(sys.argv[1]))
state = "PASSED" if m.get("passed") else "NOT USED"
backup = " (backup model)" if m.get("is_backup") else ""
print(f"   {m['slot']}: {m['name']}{backup} - {state}")
PY
done
[ "$found" = 0 ] && echo "   not checked yet"

echo; echo "== Cases finished (per model: round 1 / round 2 of the 3x3 team) =="
total=0
for file in results/*/cases.json; do
    [ -f "$file" ] || continue
    n=$(grep -o '"case_id": "[^"]*"' "$file" | grep -vc validation)
    total=$((total + n))
done
if [ "$total" = 0 ]; then
    echo "   the cases are not built yet (step 1)"
else
    for s in M1 M2 M3; do
        r1=$(find results/*/round1/$s -name "*.json" 2>/dev/null | wc -l)
        r2=$(find results/*/round2/$s -name "*.json" 2>/dev/null | wc -l)
        echo "   $s: round 1 $r1 of $total   |   round 2 $r2 of $total"
    done
fi

if [ -f PROGRESS.txt ]; then
    echo; echo "== Latest progress (the whole history is in PROGRESS.txt) =="
    tail -n 12 PROGRESS.txt
fi

echo; echo "== Errors =="
if [ -f ERRORS.txt ]; then
    echo "   $(grep -c '^=====' ERRORS.txt) problem(s) - open ERRORS.txt. The latest one:"
    grep -A 3 '^=====' ERRORS.txt | tail -n 3 | sed 's/^/   /'
else
    echo "   none"
fi
[ -f results/REPORT.md ] && echo && echo "The report is ready: results/REPORT.md"
exit 0

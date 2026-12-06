#!/bin/bash
# Run a command and keep proof of what the machine was doing while it ran.
#
#   tools/proof.sh LABEL INTERVAL_S -- command [args...]
#   e.g. tools/proof.sh gemma3-12b_default 30 -- python -m sfb.run configs/x.json --out results/x.jsonl
#
# Writes results/proof/<timestamp>_<LABEL>/ (or $PROOF_DIR/<timestamp>_<LABEL>/):
#   000_start.png, 001_during.png, ..., NNN_end.png   screenshots of the btop window
#   metrics.csv   one row per screenshot: swap, memory pressure, battery, ollama ps
#   run.log       the command's own output
#
# Keep btop open and visible in a terminal window before starting. If the btop window
# cannot be found by title (it needs Screen Recording permission), the whole main display
# is captured instead.
set -u

if [ $# -lt 4 ] || [ "$3" != "--" ]; then
  echo "usage: $0 LABEL INTERVAL_S -- command [args...]" >&2
  exit 2
fi
label=$1; interval=$2; shift 3

dir="${PROOF_DIR:-results/proof}/$(date +%Y%m%d-%H%M%S)_${label}"
mkdir -p "$dir"

# Find the btop window once. Prints nothing if there is no match or no permission.
wid=$(swift - 2>/dev/null <<'SWIFT'
import CoreGraphics
let opts = CGWindowListOption(arrayLiteral: .optionOnScreenOnly, .excludeDesktopElements)
if let list = CGWindowListCopyWindowInfo(opts, kCGNullWindowID) as? [[String: Any]] {
  for w in list {
    let name = (w[kCGWindowName as String] as? String) ?? ""
    if name.lowercased().contains("btop"), let n = w[kCGWindowNumber as String] { print(n); break }
  }
}
SWIFT
)
if [ -n "$wid" ]; then echo "proof: capturing btop window $wid"; else echo "proof: btop window not found, capturing main display"; fi

echo "time,phase,shot,swap_used,pressure_level,battery,ollama_ps" > "$dir/metrics.csv"
n=0; shots=0
shot() {  # $1 = phase
  local f
  f=$(printf "%s/%03d_%s.png" "$dir" "$n" "$1")
  if [ -n "$wid" ]; then screencapture -x -o -l "$wid" "$f" 2>/dev/null || screencapture -x -m "$f"
  else screencapture -x -m "$f"; fi
  local name; name=$(basename "$f")
  if [ -s "$f" ]; then shots=$((shots + 1)); else name="FAILED(no Screen Recording permission?)"; fi
  local swap pressure batt ops
  swap=$(sysctl -n vm.swapusage | sed -E 's/.*used = ([0-9.]+M).*/\1/')
  pressure=$(sysctl -n kern.memorystatus_vm_pressure_level 2>/dev/null)
  batt=$(pmset -g batt | grep -oE '[0-9]+%; [a-z ]+' | head -1)
  ops=$(ollama ps 2>/dev/null | tail -n +2 | tr -s ' ' | paste -sd'|' -)
  echo "$(date +%H:%M:%S),$1,$name,$swap,$pressure,\"$batt\",\"$ops\"" >> "$dir/metrics.csv"
  n=$((n + 1))
}

shot start
( "$@" 2>&1 | tee "$dir/run.log"; exit "${PIPESTATUS[0]}" ) &
pid=$!
while kill -0 "$pid" 2>/dev/null; do
  for _ in $(seq "$interval"); do kill -0 "$pid" 2>/dev/null || break; sleep 1; done
  kill -0 "$pid" 2>/dev/null && shot during
done
wait "$pid"; status=$?
shot end
echo "proof: $shots of $n screenshots saved, metrics.csv in $dir (command exit $status)"
exit $status

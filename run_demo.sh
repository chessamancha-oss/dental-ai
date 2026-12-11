#!/bin/bash
set -euo pipefail
DEMO_ROOT="$(cd "$(dirname "$0")" && pwd)"
PYTHON="${DENTAL_AI_PYTHON:-/opt/anaconda3/bin/python}"
MODE="${1:-precision}"
case "$MODE" in
  precision|balanced) ;;
  *) echo 'Usage: bash run_demo.sh [precision|balanced]' >&2; exit 2 ;;
esac
if [ ! -x "$PYTHON" ]; then
  echo "Python not found: $PYTHON. Set DENTAL_AI_PYTHON to your installed Python." >&2
  exit 1
fi
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export MPLCONFIGDIR="$DEMO_ROOT/project/.matplotlib"
mkdir -p "$DEMO_ROOT/output" "$MPLCONFIGDIR"
RUN_DIR="$DEMO_ROOT/output/${MODE}_$("$PYTHON" -c 'from datetime import datetime; print(datetime.now().strftime("%Y%m%d_%H%M%S_%f"))')"
"$PYTHON" -B "$DEMO_ROOT/project/run_v41.py" \
  --input "$DEMO_ROOT/inputs" \
  --output "$RUN_DIR" \
  --threshold "$MODE" \
  --max-highlights 3
"$PYTHON" -B "$DEMO_ROOT/scripts/build_comparison.py" "$RUN_DIR"
echo "Compare the originals, E0 references, and AI predictions here:"
echo "$RUN_DIR/comparison.html"

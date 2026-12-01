#!/usr/bin/env bash
# Análisis EXPLORATORIO de la revisión del artículo GECCO (2026-12-01) sobre RESULTS_ROOT/remap_confirmation:
# entropía igualada (X1), correlación parcial (X2), sin Keijzer-4/-14 (X3) y CSV de trayectorias (X4).
# Informe en meta/remap_exploratory_*/exploratory.txt (+ JSON y exploratory_traj_*.csv).
# Uso: server/run_remap_exploratory.sh
source "$(dirname "$0")/common.sh"
OUT="$RESULTS_ROOT/remap_confirmation"
activate_env; require_clean_tree
start_campaign remap_exploratory "$@"
rc=0
$PYTHON -m examples.analyze_remap_exploratory --root "$OUT" --output "$META_DIR/exploratory" \
  > "$META_DIR/exploratory_stdout.txt" 2>&1 || rc=1
finish_campaign "$rc"
cat "$META_DIR/exploratory_stdout.txt"
exit "$rc"

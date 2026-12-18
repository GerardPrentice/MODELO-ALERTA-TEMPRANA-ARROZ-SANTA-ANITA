#!/usr/bin/env bash
# ============================================================
# csvreporte.sh — Ver columnas de un CSV por prefijo
#
# USO:
#   bash csvreporte.sh <archivo.csv> <prefijo> [prefijo2 ...]
#   bash csvreporte.sh <archivo.csv> all
#
# EJEMPLOS:
#   bash csvreporte.sh results/predicciones_test.csv p_A p_B
#   bash csvreporte.sh results/predicciones_test.csv alerta acierto
#   bash csvreporte.sh data/processed/dataset_semanal.csv r_corriente y_
# ============================================================
set -euo pipefail
CSV="$1"; shift
if [[ "${1:-all}" == "all" ]]; then
  csvlook "$CSV" | less -S
  exit 0
fi
COLS=$(head -1 "$CSV" | tr ',' '\n' | grep -nE "^($(IFS='|'; echo "$*")|fecha_corte)" | cut -d: -f1 | paste -sd,)
csvcut -c "$COLS" "$CSV" | csvlook | less -S

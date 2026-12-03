#!/usr/bin/env bash
# Reproduce every figure (quick ones first). Pass --plot-only to redraw from figures/*/results.npz.
set -e
cd "$(dirname "$0")"
for s in fig1_eko_vs_eki fig6_eko_vs_deki fig2_rate_vs_h_sigma fig5_deki_sweep \
         fig7_8_darcy fig3_rate_vs_R_sigma fig4_rate_vs_J_n; do
    echo "== $s  ($(date '+%H:%M'))"
    python "experiments/$s.py" "$@"
done
echo "== done ($(date '+%H:%M'))"

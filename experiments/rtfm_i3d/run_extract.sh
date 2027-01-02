#!/bin/bash
cd "$(dirname "$0")" || exit 1
export OMP_NUM_THREADS=4
for p in orig c1; do python3 -u extract_i3d.py $p >> extract_$p.log 2>&1 || { echo "FAIL $p" >> extract_status.txt; exit 1; }; echo "OK $p $(date)" >> extract_status.txt; done

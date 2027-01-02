#!/bin/bash
# one run at a time, so that other jobs on the GPU are disturbed as little as possible
cd "$(dirname "$0")" || exit 1
for s in 42 43 44; do
  for p in orig c1; do
    if timeout 5h python3 run_rtfm.py "$p" "$s" --best > "rtfm_${p}_s${s}.log" 2>&1; then
      echo "OK $p $s $(date)" >> rtfm_status.txt
    else
      echo "FAIL $p $s $(date)" >> rtfm_status.txt
    fi
  done
done
echo "ALL $(date)" >> rtfm_status.txt

#!/bin/bash
# Numbers of the paper from the saved results. Run in runs/format/paper/ after run_format.sh.
cd "$(dirname "$0")" || exit 1
export OMP_NUM_THREADS=8
python3 bytes_per_frame.py \
  && (cd ../c1 && source ./choice.env && python3 ../paper/save_xd_c1.py) \
  && python3 size_frames.py \
  && python3 paper_numbers.py \
  && python3 ablation_boot.py \
  && python3 perclass.py ../c1/results ucfonly xdonly hetero3 \
  && python3 qual_data.py

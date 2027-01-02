#!/bin/bash
# R3D-18 features of the three file versions, then MIL ranking and RTFM (implemented again) against our model,
# first with R3D-18 and then with CLIP features. Run in runs/format/ after run_format.sh.
cd "$(dirname "$0")/methods" || exit 1
export OMP_NUM_THREADS=8
say() { echo "$(date '+%F %T')  methods $*" >> ../status.txt; }
mkdir -p results data/metadata
cp ../../three/data/metadata/metadata_all.csv ../../three/data/metadata/val_split.csv data/metadata/
for P in orig c1 c2; do
  if python3 -u extract_r3d.py $P > results/extract_r3d_$P.txt 2>&1; then say "DONE r3d features $P"; else say "FAILED r3d features $P"; exit 1; fi
done
if python3 -u methods.py r3d > results/methods_r3d.txt 2>&1; then say "DONE methods r3d"; else say "FAILED methods r3d"; fi
if python3 -u methods.py clip > results/methods_clip.txt 2>&1; then say "DONE methods clip"; else say "FAILED methods clip"; fi
say "FINISHED"

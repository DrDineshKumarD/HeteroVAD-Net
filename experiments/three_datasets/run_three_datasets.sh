#!/bin/bash
# Chooses the feature setting (held-back videos only), makes the weakly supervised ShanghaiTech split, then trains
# and tests the single-dataset, three-dataset and leave-one-dataset-out models, seeds 42-44. Run in runs/three/.
# First: run_clip.sh, run_xdonly.sh, runs/features/run_feature_settings.sh, and the two list files in
# data/external_splits/.
cd "$(dirname "$0")" || exit 1
export OMP_NUM_THREADS=8
R8=$PWD
mkdir -p results/logs/three
say() { echo "$(date '+%F %T')  $*" >> "$R8/status.txt"; }

python3 choose_setting.py > results/choice.txt 2>&1 || { say "FAILED choose"; exit 1; }
source ./choice.env
say "features chosen: $SETTING"
python3 make_shanghaitech_split.py > results/split.txt 2>&1 || { say "FAILED split"; exit 1; }

run() {   # $1 = label for the log, rest = command
  local label=$1; shift
  if "$@" > "$R8/results/logs/three/$label.txt" 2>&1; then say "DONE $label"; else say "FAILED $label"; return 1; fi
}

train() { run "train_$1_$2" python3 -u train_features.py --seed "$2" --run_name "clip_$1_seed$2" "${@:3}"; }
for S in 42 43 44; do
  train shpre $S --stage sh_pretrain && train shonly $S --stage sh --init checkpoints/clip_shpre_seed${S}_best.pth
  train hetero3 $S --stage multi --datasets ucf,xd,sh --init "${PRE}${S}_best.pth"
  train noSH $S --stage multi --datasets ucf,xd --init "${PRE}${S}_best.pth"
  train noXD $S --stage multi --datasets ucf,sh --init "${PRE}${S}_best.pth"
  train noUCF $S --stage multi --datasets xd,sh --init "${XDPRE}${S}_best.pth"
  ln -sf "${UCFONLY}${S}_best.pth" checkpoints/clip_ucfonly_seed${S}_best.pth
  ln -sf "${XDONLY}${S}_best.pth" checkpoints/clip_xdonly_seed${S}_best.pth
  for M in shonly hetero3 noSH noXD noUCF ucfonly xdonly; do
    run "test_${M}_$S" python3 -u evaluate_features.py --checkpoint checkpoints/clip_${M}_seed${S}_best.pth --tag clip_${M}_seed$S
  done
done
run xdframes python3 -u evaluate_xd_frames.py shonly hetero3 noSH noXD noUCF ucfonly xdonly
run summary python3 -u summarize.py
say "FINISHED"

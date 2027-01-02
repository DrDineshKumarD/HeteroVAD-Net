#!/bin/bash
# File-format study on ShanghaiTech: the file-size test, the C1 conversion, then for C1 and C2: features,
# training (three seeds side by side), tests and cross tests. At the end, the ablation on C1.
# Run in runs/format/ after runs/three/run_three_datasets.sh.
cd "$(dirname "$0")" || exit 1
R9=$PWD; REPO=$(cd ../.. && pwd); R8=$REPO/runs/three
TMP="${HV_TMP:-$REPO/large_files}"
export OMP_NUM_THREADS=8
say() { echo "$(date '+%F %T')  $*" >> "$R9/status.txt"; }
mkdir -p results
if python3 -u filesize_test.py > results/filesize_test.txt 2>&1; then say "DONE file-size test"; else say "FAILED file-size test"; fi
python3 -u convert_c1.py > results/convert_c1.txt 2>&1 || { say "FAILED conversion"; exit 1; }
say "DONE conversion"

# C1 reads the converted ShanghaiTech videos; C2 keeps the video list of the three-dataset study.
ORIG=$(source "$R8/choice.env" && echo "$FEATURE_ROOT")   # features of the original files
cp "$R8/data/metadata/metadata_all.csv" c2/data/metadata/
for P in c1 c2; do
  cp "$R8/data/metadata/val_split.csv" $P/data/metadata/
  sed "s|^export FEATURE_ROOT=.*|export FEATURE_ROOT='$TMP/feat_$P'|" "$R8/choice.env" > $P/choice.env
  # only ShanghaiTech changes: the other features are those of the original files
  mkdir -p "$TMP/feat_$P"
  for d in ucfcrime xdviolence ucsd avenue; do ln -sfn "$ORIG/$d" "$TMP/feat_$P/$d"; done
done

MODELS="ucfonly xdonly shonly hetero3 noSH noXD noUCF"
for P in c1 c2; do
  cd "$R9/$P" || exit 1
  source ./choice.env
  mkdir -p results/logs
  run() { local label=$1; shift; if "$@" > "results/logs/$label.txt" 2>&1; then say "$P DONE $label"; else say "$P FAILED $label"; return 1; fi; }
  SCRIPT=extract_features.py; [ $P = c2 ] && SCRIPT=extract_c2.py
  run extract python3 -u $SCRIPT || exit 1
  train() { run "train_$1_$2" python3 -u train_features.py --seed "$2" --run_name "clip_$1_seed$2" "${@:3}"; }
  seed_train() {
    local S=$1
    train shpre $S --stage sh_pretrain && train shonly $S --stage sh --init checkpoints/clip_shpre_seed${S}_best.pth
    train hetero3 $S --stage multi --datasets ucf,xd,sh --init "${PRE}${S}_best.pth"
    if [ $P = c1 ]; then
      train noXD $S --stage multi --datasets ucf,sh --init "${PRE}${S}_best.pth"
      train noUCF $S --stage multi --datasets xd,sh --init "${XDPRE}${S}_best.pth"
    fi
  }
  for S in 42 43 44; do seed_train $S & done; wait
  say "$P training finished"
  for S in 42 43 44; do
    for M in ucfonly xdonly noSH; do ln -sfn "$R8/checkpoints/clip_${M}_seed${S}_best.pth" checkpoints/clip_${M}_seed${S}_best.pth; done
  done
  [ $P = c2 ] && MODELS_P="ucfonly xdonly shonly hetero3 noSH" || MODELS_P="$MODELS"
  seed_test() {
    local S=$1
    for M in $MODELS_P; do   # trained with this protocol (ucfonly, xdonly, noSH never saw ShanghaiTech)
      run "test_${M}_$S" python3 -u evaluate_features.py --checkpoint checkpoints/clip_${M}_seed${S}_best.pth --tag clip_${M}_seed$S
    done
    for M in shonly hetero3 noXD noUCF; do   # trained on the ORIGINAL files, tested with this protocol
      run "cross_orig_${M}_$S" python3 -u evaluate_features.py --checkpoint $R8/checkpoints/clip_${M}_seed${S}_best.pth --tag cross_orig_${M}_seed$S
    done
    for M in shonly hetero3; do   # trained with this protocol, tested on the ORIGINAL files
      run "cross_back_${M}_$S" env FEATURE_ROOT="$ORIG" python3 -u evaluate_features.py --checkpoint checkpoints/clip_${M}_seed${S}_best.pth --tag cross_back_${M}_seed$S
    done
  }
  for S in 42 43 44; do seed_test $S & done; wait
  if [ $P = c1 ]; then run xdframes python3 -u evaluate_xd_frames.py $MODELS_P; else run xdframes python3 -u evaluate_xd_frames.py shonly hetero3; fi
  run summary python3 -u summarize.py
  say "$P FINISHED"
done
cd "$R9/c1" || exit 1
say "ablation started"
bash run_ablation_all.sh > results/logs/abl_all.txt 2>&1
cd "$R9" || exit 1
if python3 -u summarize_format.py > results/summarize_format.txt 2>&1; then say "DONE summary"; else say "FAILED summary"; fi
say "ALL_FINISHED"

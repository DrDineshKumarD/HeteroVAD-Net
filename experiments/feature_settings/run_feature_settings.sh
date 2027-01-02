#!/bin/bash
# Two other feature settings, each with three models (UCF-only, XD-only, two-dataset joint model), seeds 42-44.
#   b16x4 : CLIP ViT-B/16, 4 frames per 16 averaged      l14 : CLIP ViT-L/14, middle frame
# Uses the original ShanghaiTech split. Features and ViT-L/14 weights go to $HV_TMP (default: large_files/).
cd "$(dirname "$0")" || exit 1
export OMP_NUM_THREADS=8
L=results/logs/features
TMP="${HV_TMP:-$(cd ../.. && pwd)/large_files}"
mkdir -p "$L" "$TMP/clip-vit-large-patch14"
say() { echo "$(date '+%F %T')  $*" >> "$L/status.txt"; }

get_l14() {
  base=https://huggingface.co/openai/clip-vit-large-patch14/resolve/main
  d="$TMP/clip-vit-large-patch14"
  for f in config.json preprocessor_config.json model.safetensors; do
    [ -s "$d/$f" ] && continue
    curl -sSfL --retry 3 -o "$d/$f.part" "$base/$f" && mv "$d/$f.part" "$d/$f" || return 1
  done
  [ "$(stat -c %s "$d/model.safetensors")" = 1710540580 ]
}

one() {   # $1 = setting name; features come from FEATURE_ROOT
  N=$1
  say "START features $N"
  python3 -u extract_features.py > "$L/features_$N.txt" 2>&1 || { say "FAILED features $N"; return 1; }
  say "DONE features $N"
  for S in 42 43 44; do
    say "START train $N seed $S"
    python3 -u train_features.py --stage pretrain --seed "$S" --run_name "clip_${N}_pretrain_seed$S" > "$L/train_${N}_pretrain_$S.txt" 2>&1 \
      && python3 -u train_features.py --stage ucf --seed "$S" --run_name "clip_${N}_ucfonly_seed$S" \
           --init "checkpoints/clip_${N}_pretrain_seed${S}_best.pth" > "$L/train_${N}_ucfonly_$S.txt" 2>&1 \
      && python3 -u train_features.py --stage multi --datasets ucf,xd --seed "$S" --run_name "clip_${N}_hetero_seed$S" \
           --init "checkpoints/clip_${N}_pretrain_seed${S}_best.pth" > "$L/train_${N}_hetero_$S.txt" 2>&1 \
      && python3 -u train_features.py --stage xd_pretrain --seed "$S" --run_name "clip_${N}_xdpretrain_seed$S" > "$L/train_${N}_xdpretrain_$S.txt" 2>&1 \
      && python3 -u train_features.py --stage xd --seed "$S" --run_name "clip_${N}_xdonly_seed$S" \
           --init "checkpoints/clip_${N}_xdpretrain_seed${S}_best.pth" > "$L/train_${N}_xdonly_$S.txt" 2>&1 \
      || { say "FAILED train $N seed $S"; continue; }
    for m in ucfonly xdonly hetero; do
      say "START test $N $m seed $S"
      if python3 -u evaluate_features.py --checkpoint "checkpoints/clip_${N}_${m}_seed${S}_best.pth" --tag "clip_${N}_${m}_seed$S" > "$L/test_${N}_${m}_$S.txt" 2>&1; then
        say "DONE test $N $m seed $S"
      else
        say "FAILED test $N $m seed $S"
      fi
    done
  done
  say "START XD frame test $N"
  if python3 -u evaluate_xd_frames.py "${N}_ucfonly" "${N}_xdonly" "${N}_hetero" > "$L/test_${N}_xdframes.txt" 2>&1; then say "DONE XD frame test $N"; else say "FAILED XD frame test $N"; fi
}

say "START download ViT-L/14"
if get_l14; then say "DONE download ViT-L/14"; else say "FAILED download ViT-L/14"; fi
( export FEATURE_ROOT="$TMP/feat_b16x4" FRAMES_PER_SNIPPET=4; one b16x4 )
( export CLIP_DIR="$TMP/clip-vit-large-patch14" FEATURE_ROOT="$TMP/feat_l14" FEATURE_DIM=768 FRAMES_PER_SNIPPET=1; one l14 )
say "FINISHED"

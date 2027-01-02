#!/bin/bash
# Makes the working folders in runs/, one per study, each with a copy of the model code and that study's scripts.
# Run it again after a code or config change: data, features, checkpoints and results in runs/ are not deleted.
cd "$(dirname "$0")/.." || exit 1
REPO=$PWD
[ -f configs/base.yaml ] || { echo "make configs/base.yaml first (see README.md)"; exit 1; }
[ -f data/metadata/metadata_all.csv ] || { echo "make the video lists first (README.md, step 1)"; exit 1; }
[ -d models ] || { echo "download the CLIP ViT-B/16 weights first (see README.md)"; exit 1; }
mkdir -p features

code() {   # copy the model code and the settings into folder $1
  mkdir -p "$1/data/metadata"
  cp train_features.py extract_features.py evaluate_features.py evaluate_xd_frames.py eval_common.py \
     training_plan.py ablation.py "$1/"
  cp -r src configs "$1/"
}

# original ShanghaiTech split: feature settings
code runs/features
cp data/metadata/metadata_all.csv data/metadata/val_split.csv runs/features/data/metadata/
cp experiments/feature_settings/* runs/features/
ln -sfn "$REPO/features" runs/features/features
ln -sfn "$REPO/models" runs/features/models

# weakly supervised ShanghaiTech split: single-dataset, three-dataset and leave-one-dataset-out models
code runs/three
cp experiments/three_datasets/* runs/three/

# same-format ShanghaiTech: C1 and C2, other training methods, numbers of the paper
mkdir -p runs/format/paper
cp experiments/file_format/{filesize_test.py,convert_c1.py,run_format.sh,summarize_format.py,run_methods.sh} runs/format/
for p in c1 c2; do
  code runs/format/$p
  cp experiments/three_datasets/{summarize.py,run_ablation_seed.sh,run_ablation_all.sh,ablation_table.py} runs/format/$p/
done
cp experiments/file_format/extract_c2.py runs/format/c2/
code runs/format/methods
cp experiments/file_format/{extract_r3d.py,methods.py} runs/format/methods/
cp experiments/paper_numbers/* runs/format/paper/

# official RTFM code on I3D ten-crop features
code runs/rtfm
cp experiments/rtfm_i3d/* runs/rtfm/
echo "working folders are ready in runs/"

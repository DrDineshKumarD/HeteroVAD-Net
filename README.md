# HeteroVAD-Net

Code for the manuscript **"Hidden File Format Cues in CLIP-Based Weakly Supervised Video Anomaly Detection"**.

In the weakly supervised ShanghaiTech split, all abnormal videos are folders of JPEG frames and all normal videos are `.avi` files. This repository measures how much detectors depend on this difference, and trains one small anomaly detector, HeteroVAD-Net, on UCF-Crime, XD-Violence and ShanghaiTech with ShanghaiTech in one file format. The results are reported in the manuscript.

## HeteroVAD-Net

- Every video is cut into snippets of 16 frames.
- A frozen CLIP ViT-L/14 image encoder reads the middle frame of each snippet.
- A bidirectional GRU and a small head give a score to each snippet (about 1.25 million trainable parameters).
- The model is trained with five losses. Each batch holds a fixed number of videos from each source, including normal-only sequences from Avenue and UCSD.

It is compared with the same model trained on one dataset (UCF-only, XD-only, SHT-only) and with leave-one-dataset-out models.

## Setup

Python 3.10 and one NVIDIA GPU (we used an RTX A4000, 16 GB).

```bash
pip install -r requirements.txt

# CLIP ViT-B/16 weights (ViT-L/14 is downloaded by the feature-setting script)
huggingface-cli download openai/clip-vit-base-patch16 config.json pytorch_model.bin \
    --local-dir models/clip-vit-base-patch16

# dataset folders
cp configs/base.example.yaml configs/base.yaml   # then edit the paths
```

The datasets are not included. Get them from their official sources. The folder names that are expected are written in `tools/generate_metadata_*.py`. UCF-Crime also needs `Temporal_Anomaly_Annotation_for_Testing_Videos.txt`, and XD-Violence needs `annotations.txt`, each in the dataset folder.

For the weakly supervised ShanghaiTech split, put two public list files in `data/external_splits/` (see the note in that folder).

Large files (features, ViT-L/14 weights, converted videos) are written to `large_files/`. Set the variable `HV_TMP` to use another disk, with the same value for all steps.

## Run

Run the steps in this order, from the repository folder.

### 1. Make the video lists

```bash
for d in ucfcrime xdviolence shanghaitech avenue ucsd; do
    python3 tools/generate_metadata_$d.py
done
python3 tools/merge_metadata.py
```

### 2. Two-dataset models with ViT-B/16

These are used to choose the feature setting and to check the original ShanghaiTech split.

```bash
bash run_clip.sh       # features, then UCF-only and the two-dataset model, seeds 42-44
bash run_xdonly.sh     # XD-only, seeds 42-44
```

### 3. Experiments of the paper

`experiments/setup.sh` makes the working folders in `runs/`, each with a copy of the code.

```bash
bash experiments/setup.sh

# feature settings (ViT-B/16 with four frames, ViT-L/14) and a check of the original split
bash runs/features/run_feature_settings.sh
(cd runs/features && python3 check_shanghaitech_split.py)

# chosen setting, weakly supervised ShanghaiTech split, single-, three-dataset and leave-one-out models
bash runs/three/run_three_datasets.sh
(cd runs/three && source choice.env && python3 speed.py)     # computational cost, on an idle GPU

# file-size test, same-format versions C1 and C2, cross tests, ablation on C1
bash runs/format/run_format.sh
# MIL ranking and RTFM implemented again, with R3D-18 and CLIP features
bash runs/format/run_methods.sh
# numbers, bootstrap intervals, results per anomaly type and example videos
bash runs/format/paper/run_paper_numbers.sh
```

The R3D-18 weights are the torchvision Kinetics-400 weights. Download them once before `run_methods.sh`:

```bash
python3 -c "import torchvision as tv; tv.models.video.r3d_18(weights='KINETICS400_V1')"
```

### 4. Official RTFM code on I3D features

This step uses two public repositories and public I3D weights, which are not included here.

```bash
T=${HV_TMP:-$PWD/large_files}/rtfm
mkdir -p $T/src $T/weights
git clone https://github.com/tianyu0207/RTFM.git $T/src/RTFM
git -C $T/src/RTFM checkout cf938f4
git clone https://github.com/Tushar-N/pytorch-resnet3d.git $T/src/pytorch-resnet3d
git -C $T/src/pytorch-resnet3d checkout 8d3e1da
curl -L -o $T/weights/i3d_baseline.pkl \
    https://dl.fbaipublicfiles.com/video-nonlocal/i3d_baseline_32x2_IN_pretrain_400k.pkl
(cd $T/src/pytorch-resnet3d && python3 -m utils.convert_weights $T/weights/i3d_baseline.pkl $T/weights/i3d_r50_kinetics.pth)

bash runs/rtfm/run_extract.sh        # I3D ten-crop features (needs the C1 videos of run_format.sh)
bash runs/rtfm/run_rtfm_all.sh       # official RTFM code, original and C1 features, seeds 42-44
(cd runs/rtfm && python3 boot_i3d.py)
```

## Files

| Path | What it does |
|---|---|
| `extract_features.py` | CLIP features of all videos, saved once |
| `train_features.py` | Model, losses and training |
| `training_plan.py` | Loss weights, batch make-up, held-back videos |
| `evaluate_features.py` | Video-level and frame-level tests |
| `evaluate_xd_frames.py` | XD-Violence frame-level test |
| `eval_common.py` | Snippet positions, frame labels, metrics |
| `ablation.py` | Training and testing with one part removed |
| `experiments/feature_settings/` | Feature-setting comparison, check of the original split |
| `experiments/three_datasets/` | Setting choice, ShanghaiTech split, three-dataset, leave-one-out and ablation runs, speed |
| `experiments/file_format/` | File-size test, C1 and C2, cross tests, MIL, RTFM and R3D-18 |
| `experiments/paper_numbers/` | Numbers, bootstrap intervals, per-type results, example videos |
| `experiments/rtfm_i3d/` | Official RTFM code on I3D ten-crop features |
| `tools/` | Video lists for each dataset |
| `data/metadata/val_split.csv` | Held-back training videos of the two-dataset runs |

`run_ablation*.sh`, `save_xd_frames*.py`, `analysis/` and `paper_results/` belong to the earlier two-dataset version of this work.

## Notes

- **Not a test of unseen domains.** Datasets that give training samples are also tested.
- **Overlap in the splits used here.** Eight UCF-Crime test videos (all normal) are byte-identical to training videos. 533 of the 800 XD-Violence test clips come from a film or source video that also gives training clips. `experiments/paper_numbers/paper_numbers.py` also reports results without these items.
- Small differences between runs on other hardware or library versions are possible.

## Authors

- **Dinesh Kumar D**, School of Computer Science Engineering and Information Systems, Vellore Institute of Technology, Vellore, India
- **Chemmalar Selvi G** (corresponding author), same school

## Citation

```bibtex
@unpublished{dinesh2027hidden,
  title  = {Hidden File Format Cues in CLIP-Based Weakly Supervised Video Anomaly Detection},
  author = {Dinesh Kumar D and Chemmalar Selvi G},
  note   = {Manuscript},
  year   = {2027}
}
```

## License

A license has not been chosen yet.

# HeteroVAD-Net

Code for the manuscript **"Joint Multi-Dataset Training With CLIP Features for Weakly Supervised Video Anomaly Detection"**.

HeteroVAD-Net is one small anomaly detector trained jointly on UCF-Crime and XD-Violence with video-level labels, plus a few normal-only sequences from ShanghaiTech, Avenue and UCSD.

- Every video is cut into snippets of 16 frames.
- A frozen CLIP ViT-B/16 image encoder reads the middle frame of each snippet.
- A bidirectional GRU and a small head give a score to each snippet (1.19 million trainable parameters).
- The model is trained with five losses, and each batch holds a fixed number of videos from each source.

It is compared with the same model trained only on UCF-Crime (UCF-only) or only on XD-Violence (XD-only).

## Results

Percent, mean of three seeds (42, 43, 44).

| Model | UCF-Crime video AUC | UCF-Crime frame AUC | XD-Violence video AUC | XD-Violence frame AUC | XD-Violence frame AP |
|---|---:|---:|---:|---:|---:|
| UCF-only | 96.8 | 83.9 | 88.6 | 83.6 | 59.7 |
| XD-only | 89.6 | 82.4 | 98.8 | 92.1 | 70.7 |
| HeteroVAD-Net | 96.2 | 85.2 | 98.4 | 91.7 | 72.6 |

One jointly trained model stays close to each single-dataset model on that model's own benchmark, and has the best average over the two (video AUC 97.3 against 92.7 and 94.2). It does not beat each single-dataset model on every number.

### Read this before using the numbers

- **Not a test of unseen domains.** Datasets that give training samples are also tested.
- **ShanghaiTech and UCSD do not work.** Frame AUC is about 34 on ShanghaiTech (below chance) and about 50 on UCSD (chance), for all three models.
- **Avenue** is used for normal-only training only; no frame-level result is reported.
- **Overlap in the splits used here.** Eight UCF-Crime test videos (all normal) are byte-identical to training videos. 533 of the 800 XD-Violence test clips come from a film or source video that also gives training clips. `analysis/compute_numbers.py` also reports results without these items.

## Setup

Python 3.10, one NVIDIA GPU (we used an RTX A4000, 16 GB).

```bash
pip install -r requirements.txt

# CLIP weights
huggingface-cli download openai/clip-vit-base-patch16 config.json pytorch_model.bin \
    --local-dir models/clip-vit-base-patch16

# dataset folders
cp configs/base.example.yaml configs/base.yaml   # then edit the paths
```

The datasets are not included. Get them from their official sources. The folder names that are expected are written in `tools/generate_metadata_*.py`. UCF-Crime also needs `Temporal_Anomaly_Annotation_for_Testing_Videos.txt`, and XD-Violence needs `annotations.txt`, each in the dataset folder.

## Run

### 1. Make the video lists

```bash
for d in ucfcrime xdviolence shanghaitech avenue ucsd; do
    python3 tools/generate_metadata_$d.py
done
python3 tools/merge_metadata.py
```

### 2. Train and test

```bash
bash run_clip.sh          # features, then UCF-only and HeteroVAD-Net, seeds 42-44
bash run_xdonly.sh        # XD-only, seeds 42-44
python3 save_xd_frames.py # XD-Violence frame scores of all nine models
```

Progress is written to `results/logs/clip/`. Existing checkpoints and results are never overwritten.

### 3. Numbers and figures

```bash
python3 analysis/compute_numbers.py   # tables
python3 analysis/bootstrap.py         # 95% intervals of the differences
python3 analysis/make_figures.py      # result figures
```

### 4. Ablation study

One part of HeteroVAD-Net is removed at a time. Run step 2 first.

```bash
for s in 42 43 44; do bash run_ablation.sh $s; done
bash run_ablation_xdframes.sh
for p in no_bigru no_normal_only no_mil no_normality no_temporal_loss no_hard_normal no_pretrain; do
    python3 save_xd_frames_ablation.py $p
done
python3 analysis/ablation_table.py
```

## Files

| Path | What it does |
|---|---|
| `extract_features.py` | CLIP features of all videos, saved once |
| `train_features.py` | Model, losses and training of all three models |
| `training_plan.py` | Loss weights, batch make-up, held-back videos |
| `evaluate_features.py` | Video-level and frame-level tests |
| `evaluate_xd_frames.py`, `save_xd_frames*.py` | XD-Violence frame-level test |
| `eval_common.py` | Snippet positions, frame labels, metrics |
| `ablation.py` | Training and testing with one part removed |
| `analysis/` | Tables, intervals, figures, ablation table |
| `tools/` | Video lists for each dataset |
| `data/metadata/val_split.csv` | The held-back training videos used to choose checkpoints |
| `paper_results/` | Metrics and per-video scores of the reported runs |

Small differences between runs on other hardware or library versions are possible.

An earlier version of this project used a CNN trained from scratch instead of CLIP features. Its results do not belong to this manuscript.

## Authors

- **Dinesh Kumar D**, School of Computer Science Engineering and Information Systems, Vellore Institute of Technology, Vellore, India
- **Chemmalar Selvi G** (corresponding author), same school

## Citation

```bibtex
@unpublished{dinesh2026heterovad,
  title  = {Joint Multi-Dataset Training With CLIP Features for Weakly Supervised Video Anomaly Detection},
  author = {Dinesh Kumar D and Chemmalar Selvi G},
  note   = {Manuscript},
  year   = {2026}
}
```

## License

A license has not been chosen yet.

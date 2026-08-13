# HeteroVAD-Net

## Heterogeneous-Supervision Learning for Robust Cross-Dataset Video Anomaly Detection

HeteroVAD-Net is a video anomaly detection framework designed to learn from multiple surveillance datasets with heterogeneous supervision. The framework jointly utilizes weakly labeled normal and abnormal videos together with normal-only surveillance sequences within a shared spatial-temporal architecture.

The project supports heterogeneous input formats, including compressed video files and ordered frame folders, through a unified clip-construction pipeline. A custom CNN extracts frame-level spatial representations, while a bidirectional GRU models temporal dependencies. A supervision-aware objective combines multiple loss components according to the annotation type available for each training sample.

---

## Overview

Most video anomaly detection methods are developed using a single dataset and a uniform supervision strategy. However, publicly available surveillance datasets differ considerably in:

* scene characteristics,
* anomaly categories,
* camera viewpoints,
* illumination conditions,
* video formats,
* annotation granularity, and
* supervision type.

HeteroVAD-Net addresses this issue by integrating heterogeneous datasets within a common training framework.

The current implementation uses five benchmark datasets:

| Dataset        | Training Supervision    | Primary Role                        |
| -------------- | ----------------------- | ----------------------------------- |
| UCF-Crime      | Weak video-level labels | Baseline and heterogeneous training |
| XD-Violence    | Weak video-level labels | Heterogeneous training              |
| UCSD Ped1/Ped2 | Normal-only training    | Heterogeneous normality learning    |
| ShanghaiTech   | Normal-only training    | Heterogeneous normality learning    |
| Avenue         | Normal-only training    | Heterogeneous normality learning    |

Frame-level or pixel-level annotations are used only for evaluation when compatible ground truth is available.

---

## Framework

HeteroVAD-Net consists of the following major components:

1. Unified heterogeneous dataset representation
2. Unified clip construction
3. Frame-level CNN spatial encoder
4. Bidirectional GRU temporal encoder
5. Multi-granularity anomaly scoring
6. Supervision-aware heterogeneous batch construction
7. Supervision-aware adaptive loss
8. Video-level and frame-level inference

The framework uses one shared model across all datasets without introducing dataset-specific feature extractors or classifiers.

---

## Model Architecture

Each input clip contains:

```text
16 RGB frames
224 × 224 resolution
```

The input tensor has the form:

```text
[B, T, C, H, W]
```

where:

```text
T = 16
C = 3
H = W = 224
```

### Spatial Encoder

The custom four-stage CNN uses the following channel progression:

```text
3 → 32 → 64 → 128 → 256
```

The first convolution uses:

```text
Kernel size: 7 × 7
Stride: 2
Padding: 3
```

The remaining convolutional stages use:

```text
Kernel size: 3 × 3
Stride: 2
Padding: 1
```

Each convolution is followed by batch normalization and ReLU activation.

Adaptive average pooling produces a 256-dimensional representation for each frame.

No externally pretrained visual backbone is used.

### Temporal Encoder

Temporal dependencies are modeled using a single-layer bidirectional GRU.

```text
Input dimension: 256
Hidden dimension: 256 per direction
Bidirectional output: 512
Projection: 512 → 256
```

### Anomaly Scoring

Position-wise anomaly logits are generated for every temporal position in a clip.

For clip-level anomaly prediction, the four highest temporal logits are averaged:

```text
Within-clip aggregation: Top-4
```

For complete-video evaluation, the five highest clip-level scores are averaged:

```text
Video aggregation: Mean of Top-5 clip scores
```

---

## Heterogeneous Supervision

Three sample groups are used during heterogeneous training:

```text
Weak abnormal videos
Weak normal videos
Normal-only sequences
```

The total optimization objective consists of:

```text
Video-level classification loss
Multiple-instance ranking loss
Normality regularization loss
Temporal consistency loss
Hard-normal suppression loss
```

The heterogeneous training configuration used in the reported experiments is:

| Loss Component           | Weight |
| ------------------------ | -----: |
| Video classification     |    1.0 |
| MIL ranking              |    1.0 |
| Normality regularization |    0.2 |
| Temporal consistency     |    0.1 |
| Hard-normal suppression  |    0.3 |

Additional parameters:

```text
MIL margin = 1.0
Hard-normal threshold = 0.5
```

---

## Repository Structure

```text
HeteroVAD-Net/
│
├── configs/
│   └── base.example.yaml
│
├── data/
│   └── metadata/
│       └── .gitkeep
│
├── figures/
│   ├── frame_score_timeline.pdf
│   ├── frame_score_timeline.png
│   ├── qualitative_examples_clean.pdf
│   ├── qualitative_examples_clean.png
│   ├── qualitative_selected_frames.csv
│   ├── threshold_sensitivity.pdf
│   ├── threshold_sensitivity.png
│   ├── threshold_sensitivity_values.csv
│   ├── video_level_comparison.pdf
│   └── video_level_comparison.png
│
├── results/
│   ├── cross_dataset/
│   ├── final_summary/
│   ├── frame_level/
│   ├── logs/
│   └── within_dataset/
│
├── src/
│   ├── datasets/
│   │   ├── __init__.py
│   │   ├── heterovad_dataset.py
│   │   └── unified_clip_constructor.py
│   ├── losses/
│   │   ├── __init__.py
│   │   └── adaptive_loss.py
│   └── models/
│       ├── __init__.py
│       └── heterovad_net.py
│
├── tools/
│   ├── check_dataset_paths.py
│   ├── generate_metadata_avenue.py
│   ├── generate_metadata_shanghaitech.py
│   ├── generate_metadata_ucfcrime.py
│   ├── generate_metadata_ucsd.py
│   ├── generate_metadata_xdviolence.py
│   ├── merge_metadata.py
│   └── ...
│
├── generate_fig4.py
├── generate_fig5.py
├── generate_fig6.py
├── generate_fig7.py
│
├── train_ucf_balanced_v2.py
├── train_hetero_multidataset_v1.py
│
├── test_ucf_video_level.py
├── test_ucf_multiclip_video_level.py
├── test_ucf_multiclip_video_level_hetero.py
├── test_cross_dataset_video_level.py
├── test_cross_dataset_video_level_hetero.py
├── test_ucf_frame_level.py
├── test_ucf_frame_level_hetero.py
├── test_ucsd_frame_level_hetero.py
├── test_shanghaitech_frame_level_hetero.py
│
├── requirements.txt
├── .gitignore
└── README.md
```

Generated metadata CSV files, trained checkpoints, and large frame-level score arrays are intentionally excluded from version control.

---

## Installation

### 1. Clone the Repository

```bash
git clone <YOUR-GITHUB-REPOSITORY-URL>
cd HeteroVAD-Net
```

### 2. Create a Python Environment

The reported experiments were performed using Python 3.11.15.

```bash
conda create -n heterovad python=3.11
conda activate heterovad
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

The experimental environment used:

```text
Python       3.11.15
PyTorch      2.5.1
NumPy        2.4.6
pandas       3.0.3
OpenCV       4.13.0
scikit-learn 1.9.0
PyYAML       6.0.3
SciPy        1.17.1
Matplotlib   3.11.0
Pillow       12.2.0
```

The reported GPU experiments used PyTorch 2.5.1 with CUDA 12.1.

---

## Dataset Configuration

The datasets themselves are **not included** in this repository.

Download the corresponding datasets from their official sources and configure their locations locally.

Create the local configuration file:

```bash
cp configs/base.example.yaml configs/base.yaml
```

Edit it using:

```bash
nano configs/base.yaml
```

Example configuration:

```yaml
project:
  name: "HeteroVAD-Net"

datasets:
  ucfcrime: "/path/to/UCF-Crime"
  shanghaitech: "/path/to/ShanghaiTech"
  avenue: "/path/to/Avenue"
  ucsd: "/path/to/UCSD"
  xdviolence: "/path/to/XD-Violence"

input:
  clip_len: 16
  frame_size: 224
  train_stride: 8
  test_stride: 4
  channels: 3

training:
  batch_size: 8
  epochs: 30
  learning_rate: 0.0001
  weight_decay: 0.0001
  num_workers: 4
  device: "cuda"

loss_weights:
  mil: 1.0
  normality: 1.0
  temporal: 0.1
  hard_normal: 0.1
  frame: 0.0
  pixel: 0.0

output:
  checkpoints: "checkpoints"
  results: "results"
```

`configs/base.yaml` is ignored by Git so that machine-specific dataset paths are not published.

---

## Metadata Generation

Metadata files are generated locally from the configured datasets.

### UCF-Crime

```bash
python tools/generate_metadata_ucfcrime.py
```

### XD-Violence

```bash
python tools/generate_metadata_xdviolence.py
```

### ShanghaiTech

```bash
python tools/generate_metadata_shanghaitech.py
```

### Avenue

```bash
python tools/generate_metadata_avenue.py
```

### UCSD

```bash
python tools/generate_metadata_ucsd.py
```

After generating the individual metadata files, merge them using:

```bash
python tools/merge_metadata.py
```

The merged metadata file is generated as:

```text
data/metadata/metadata_all.csv
```

Generated metadata CSV files are excluded from Git because they contain machine-specific dataset paths.

---

## Dataset Statistics Used in the Study

The unified metadata representation used in the experiments contained:

```text
Total sequences:     7,225
Training sequences:  5,959
Testing sequences:   1,266
```

Dataset composition:

| Dataset        | Train | Test |
| -------------- | ----: | ---: |
| UCF-Crime      | 1,610 |  290 |
| XD-Violence    | 3,953 |  800 |
| ShanghaiTech   |   330 |  107 |
| Avenue         |    16 |   21 |
| UCSD Ped1/Ped2 |    50 |   48 |

Input representation:

```text
Video files:   7,020
Frame folders:   205
```

---

## Training

The experimental procedure contains two stages.

### Stage 1 — UCF-Crime Baseline Training

The UCF-Crime baseline is trained first using weak video-level supervision.

```bash
python train_ucf_balanced_v2.py
```

The reported baseline configuration uses:

```text
Epochs:             10
Batch size:          8
Batches per epoch: 100
Clip length:        16
Frame resolution:  224 × 224
Learning rate:      1e-4
Weight decay:       1e-4
```

The trained baseline checkpoint is subsequently used to initialize heterogeneous training.

### Stage 2 — Heterogeneous Multi-Dataset Training

Heterogeneous training is performed using:

```bash
python train_hetero_multidataset_v1.py
```

The reported experimental configuration can be executed as:

```bash
python train_hetero_multidataset_v1.py \
    --epochs 5 \
    --batches_per_epoch 100 \
    --batch_size 8 \
    --clip_len 16 \
    --frame_size 224 \
    --lr 1e-4 \
    --weight_decay 1e-4 \
    --num_workers 4
```

By default, the script attempts to initialize the model using:

```text
checkpoints/ucf_balanced_best.pth
```

A different checkpoint can be specified using:

```bash
python train_hetero_multidataset_v1.py \
    --pretrained_checkpoint /path/to/checkpoint.pth
```

The reported HeteroVAD-Net experiments use UCF-Crime pretraining followed by five heterogeneous fine-tuning epochs.

---

## Video-Level Evaluation

### UCF-Crime Baseline

```bash
python test_ucf_multiclip_video_level.py
```

### UCF-Crime Heterogeneous Model

```bash
python test_ucf_multiclip_video_level_hetero.py
```

### Strict Cross-Dataset Transfer

Evaluate the UCF-Crime-trained baseline on XD-Violence:

```bash
python test_cross_dataset_video_level.py \
    --dataset xdviolence \
    --split test \
    --eval_stride 128
```

Supported dataset names are:

```text
xdviolence
ucsd
shanghaitech
avenue
```

### Heterogeneous Multi-Dataset Evaluation

```bash
python test_cross_dataset_video_level_hetero.py \
    --dataset xdviolence \
    --split test \
    --eval_stride 128
```

---

## Frame-Level Evaluation

### UCF-Crime Baseline

```bash
python test_ucf_frame_level.py
```

### UCF-Crime Heterogeneous Model

```bash
python test_ucf_frame_level_hetero.py
```

### UCSD

```bash
python test_ucsd_frame_level_hetero.py
```

### ShanghaiTech

```bash
python test_shanghaitech_frame_level_hetero.py
```

Avenue is retained as a normal-only heterogeneous training source in the reported study, but quantitative frame-level results are not reported because the locally available annotation files could not be reliably converted into valid binary frame labels.

---

## Experimental Results

### Video-Level Results

| Dataset     | Model             | ROC-AUC | PR-AUC | F1@0.5 |
| ----------- | ----------------- | ------: | -----: | -----: |
| UCF-Crime   | UCF-Only Baseline |  0.8619 | 0.8543 | 0.7581 |
| UCF-Crime   | HeteroVAD-Net     |  0.8537 | 0.8087 | 0.7688 |
| XD-Violence | UCF-Only Baseline |  0.5101 | 0.6420 | 0.7248 |
| XD-Violence | HeteroVAD-Net     |  0.6295 | 0.7557 | 0.7230 |
| UCSD        | UCF-Only Baseline |  0.6941 | 0.7750 | 0.6286 |
| UCSD        | HeteroVAD-Net     |  0.7185 | 0.7847 | 0.6286 |

The largest video-level improvement is observed on XD-Violence:

```text
ROC-AUC: 0.5101 → 0.6295
PR-AUC:  0.6420 → 0.7557
```

---

## Frame-Level Results

| Dataset      | Model             | ROC-AUC | PR-AUC | F1@0.5 | Best F1 |
| ------------ | ----------------- | ------: | -----: | -----: | ------: |
| UCF-Crime    | UCF-Only Baseline |  0.7301 | 0.1407 | 0.2385 |  0.2811 |
| UCF-Crime    | HeteroVAD-Net     |  0.7536 | 0.1650 | 0.2239 |  0.2643 |
| UCSD         | HeteroVAD-Net     |  0.6057 | 0.4259 | 0.3752 |  0.4861 |
| ShanghaiTech | HeteroVAD-Net     |  0.4165 | 0.3671 | 0.0373 |  0.5962 |

Heterogeneous training improves UCF-Crime frame-level anomaly ranking:

```text
ROC-AUC: 0.7301 → 0.7536
PR-AUC:  0.1407 → 0.1650
```

The ShanghaiTech result highlights the remaining challenge of severe scene variation, domain shift, and dataset-dependent anomaly-score calibration.

---

## Experimental Protocols

Three evaluation settings are distinguished.

### Within-Dataset Evaluation

The UCF-Crime-trained model is evaluated on the UCF-Crime test set.

### Strict Transfer

The UCF-Crime-only model is directly evaluated on a target dataset that was completely excluded from its training.

Examples:

```text
UCF-Crime → XD-Violence
UCF-Crime → UCSD
```

### Heterogeneous Multi-Dataset Evaluation

The final HeteroVAD-Net model is evaluated on datasets that contributed weakly labeled or normal-only samples during heterogeneous training.

These results therefore represent target-exposed heterogeneous multi-dataset evaluation and should not be interpreted as strict unseen-domain generalization.

---

## Generated Figures

Scripts are provided for reproducing the principal experimental visualizations:

```bash
python generate_fig4.py
python generate_fig5.py
python generate_fig6.py
python generate_fig7.py
```

The repository includes visualizations for:

* video-level ROC-AUC and PR-AUC comparison,
* temporal anomaly-score analysis,
* qualitative localization examples, and
* decision-threshold sensitivity.

---

## Pretrained Checkpoints

Trained `.pth` checkpoint files are intentionally excluded from the main Git repository.

The principal model checkpoints used in the study are:

```text
ucf_balanced_v2_best.pth
hetero_multidataset_v1_best.pth
```

Checkpoint files may be distributed separately through a GitHub Release or an external archival repository.

---

## Hardware Used

The reported experiments were performed using:

```text
Operating System: Ubuntu 24.04.4 LTS
CPU:              Intel Core i9-12900K
System Memory:    31 GB
GPU:              NVIDIA RTX A4000
GPU Memory:       15.6 GB
CUDA:             12.1
Python:           3.11.15
PyTorch:          2.5.1+cu121
```

---

## Limitations

The current implementation has several limitations:

* heterogeneous target datasets contribute training samples and therefore their final results should not be interpreted as strict unseen-domain evaluation;
* leave-one-dataset-out experiments are not currently included;
* complete dataset-removal and loss-component ablation experiments are not included;
* frame-level localization remains challenging under strong domain shift;
* anomaly-score calibration differs substantially across datasets;
* Avenue frame-level quantitative evaluation is not reported in the current experimental pipeline; and
* pretrained checkpoints are distributed separately from the source repository.

---

## Citation

If you use this repository in your research, please cite the corresponding work:

```bibtex
@article{dinesh2026heterovad,
  title  = {HeteroVAD-Net: Heterogeneous-Supervision Learning for Robust Cross-Dataset Video Anomaly Detection},
  author = {Dinesh Kumar D and Chemmalar Selvi G},
  year   = {2026}
}
```

The citation information will be updated after publication details become available.

---

## Authors

**Dinesh Kumar D**
School of Computer Science Engineering and Information Systems
Vellore Institute of Technology
Vellore, Tamil Nadu, India

**Chemmalar Selvi G**
School of Computer Science Engineering and Information Systems
Vellore Institute of Technology
Vellore, Tamil Nadu, India

Corresponding Author: **Chemmalar Selvi G**

---

## License

A repository license will be specified before the public release of the project.

---

## Acknowledgment

This repository accompanies the research work:

**HeteroVAD-Net: Heterogeneous-Supervision Learning for Robust Cross-Dataset Video Anomaly Detection**

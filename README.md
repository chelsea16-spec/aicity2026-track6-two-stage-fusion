# AI City Challenge 2026 Track 6: Two-Stage Multi-Model Fusion

Implementation and experiment pipeline developed by **Team lyx (Team ID: 315)**
for the **AI City Challenge 2026 Track 6: Cross-City Object Detection**.

This repository implements the method described in:

> **Decoupled Two-Stage Fusion with Scale-Aware Geometric Refinement for Cross-City Object Detection**

The proposed framework combines **RF-DETR Large** and **DEIMv2 Large**
through a decoupled two-stage prediction-space fusion strategy.

- **Official General Leaderboard mAP:** 0.4060
- **Final Rank:** 7
- **Track:** AI City Challenge 2026 Track 6
- **Models:** RF-DETR Large + DEIMv2 Large
- **Fusion:** Weighted Boxes Fusion (WBF) + Small-Object Refinement (SOR)

---

## Overview

Cross-city object detection requires models to generalize across different
cities, cameras, viewpoints, object scales, and environmental conditions.

Instead of relying on a single detector, our approach combines predictions
from heterogeneous detector architectures and multiple input resolutions.

The final framework consists of two stages:

1. **Stage 1 — Three-model Weighted Boxes Fusion**
   - RF-DETR Large, epoch 3, resolution 704
   - DEIMv2 Large, epoch 3, resolution 640
   - DEIMv2 Large, epoch 3, resolution 800

2. **Stage 2 — Small-Object Refinement**
   - RF-DETR Large, epoch 10, resolution 704
   - Used only as an auxiliary geometric refinement source for small objects

The final system achieves **0.4060 mAP** on the official AI City Challenge
2026 Track 6 General Leaderboard.

---

## Architecture

<p align="center">
  <img src="assets/pipeline.png" width="850" alt="Two-stage multi-model fusion pipeline">
</p>

<p align="center">
  <em>
    Overall architecture of the proposed two-stage framework.
    Stage 1 performs multi-model WBF, while Stage 2 refines small-object
    bounding-box coordinates using an auxiliary RF-DETR model.
  </em>
</p>

The overall prediction pipeline is:

```text
                       ┌─ RF-DETR Large e3 (704)
                       │
Input / Dataset ───────┼─ DEIMv2 Large e3 (640)
                       │
                       └─ DEIMv2 Large e3 (800)
                                 │
                                 ▼
                       Stage 1: Three-model WBF
                                 │
                                 ▼
                          Base Predictions
                                 │
                                 │
RF-DETR Large e10 (704) ─────────┤
       Auxiliary Stream           │
                                 ▼
                  Stage 2: Small-Object Refinement
                                 │
                                 ▼
                        Final Predictions
                             0.4060 mAP
```

---

## Method

### Stage 1: Three-Model Weighted Boxes Fusion

The first stage combines predictions from three complementary model streams:

| Model | Epoch | Resolution | Role |
|---|---:|---:|---|
| RF-DETR Large | 3 | 704 | Architecture-diverse detector |
| DEIMv2 Large | 3 | 640 | Main DEIMv2 stream |
| DEIMv2 Large | 3 | 800 | High-resolution auxiliary stream |

Weighted Boxes Fusion (WBF) integrates overlapping detections instead of
discarding them through hard suppression.

For a cluster of overlapping bounding boxes, the fused coordinates are
computed using confidence-weighted model predictions.

Stage 1 produces the multi-model baseline used by the second-stage refinement.

---

### Stage 2: Small-Object Refinement

An additional **RF-DETR Large model trained for 10 epochs at resolution 704**
is used as an auxiliary prediction source.

Although this model has lower overall detection performance, it provides
stronger spatial information for small objects. Therefore, it is not included
directly in the global WBF ensemble.

Instead, it is used only to refine small bounding boxes already detected by
the Stage-1 prediction set.

The refinement procedure:

- selects only sufficiently small Stage-1 bounding boxes;
- searches for a same-class auxiliary prediction with sufficient overlap;
- recalibrates the bounding-box coordinates using confidence-weighted blending;
- preserves the original Stage-1 confidence score;
- does not use the auxiliary stream as an unrestricted proposal generator;
- does not arbitrarily introduce new detections.

This design allows the auxiliary model to improve localization without
propagating its lower global confidence quality into the final prediction set.

---

## Key Hyperparameters

The final framework uses the following main parameters:

| Parameter | Description | Value |
|---|---|---:|
| `small_area` | Maximum normalized area for SOR candidates | `0.0012` |
| `conf_test4` | Minimum auxiliary RF-DETR confidence | `0.10` |
| `match_iou` | Minimum IoU for Stage-2 matching | `<VERIFY_FINAL_VALUE>` |
| `base_weight` | Stage-1 coordinate weight | `1.00` |
| `test4_weight` | Auxiliary coordinate scaling factor | `1.50` |
| Stage-1 WBF IoU | IoU threshold for box clustering | `0.50` |

> **Important:** Replace `<VERIFY_FINAL_VALUE>` with the value used to produce
> the official 0.4060 submission. The paper reports a Stage-2 matching threshold
> of 0.30, while an earlier command configuration used 0.50.

---

## Main Results

The following results were obtained from the official Hafnia General
Leaderboard.

| Stage | Method | mAP | mAP50 | mAP75 | mAP_s |
|---|---|---:|---:|---:|---:|
| Single | DEIMv2 Large e3 r640 | 0.3654 | 0.5012 | 0.3810 | 0.0112 |
| 2-model | DEIMv2 r640 + RF-DETR e3 WBF | 0.3812 | 0.5230 | 0.4010 | 0.0210 |
| 3-model | Three-model WBF | 0.3896 | 0.5310 | 0.4080 | 0.0240 |
| **Final** | **Three-model WBF + SOR** | **0.4060** | **0.5430** | **0.4140** | **0.0504** |

The complete two-stage framework improves overall mAP from **0.3654 to
0.4060**, corresponding to an absolute improvement of **+0.0406 mAP**
over the main single-model DEIMv2 r640 baseline.

---

## Ablation Analysis

The step-wise improvements are:

```text
DEIMv2 Large r640
0.3654 mAP
      │
      ▼
+ RF-DETR Large e3
Two-model WBF
0.3812 mAP
      │
      ▼
+ DEIMv2 Large r800
Three-model WBF
0.3896 mAP
      │
      ▼
+ RF-DETR e10 Small-Object Refinement
Final Method
0.4060 mAP
```

Stage 1 improves the single-model baseline from **0.3654 to 0.3896 mAP**.

Stage 2 then provides an additional **+0.0164 mAP** improvement:

```text
0.3896 → 0.4060
```

Small-object performance also improves substantially:

```text
Stage-1 Three-model WBF mAP_s : 0.0240
Final Two-stage Method mAP_s   : 0.0504
```

---

## Qualitative Results

### Detection Miss Recovery

A single detector may miss distant or low-contrast objects.
Prediction-space fusion allows detections from complementary model streams
to recover some of these missed objects.

<p align="center">
  <img src="assets/detection_recovery.png" width="850" alt="Detection miss recovery">
</p>

<p align="center">
  <em>
    Example of a target missed by a standalone detector and recovered by the
    proposed multi-model fusion framework.
  </em>
</p>

---

### Small-Object Localization Refinement

The Stage-2 SOR module primarily improves bounding-box localization rather
than performing complete re-detection.

<p align="center">
  <img src="assets/sor_refinement.png" width="850" alt="Small-object localization refinement">
</p>

<p align="center">
  <em>
    Example of Stage-1 bounding-box localization refined by the Stage-2
    Small-Object Refinement module.
  </em>
</p>

---

## Repository Structure

```text
.
├── fusion/
│   ├── two_model_wbf.py
│   ├── three_model_wbf.py
│   └── small_object_refinement.py
│
├── inference/
│   ├── inference_rfdetr.py
│   ├── inference_deimv2.py
│   └── evaluate_sample_outputs.py
│
├── scripts/
│   ├── train.py
│   ├── train_deimv2.py
│   ├── validate_rfdetr.py
│   └── validate_deimv2.py
│
├── visualization/
│   └── visualize_images.py
│
├── src/
│   └── trainer_object_detection/
│
├── third_party/
│   └── DEIMv2/
│
├── assets/
│   ├── pipeline.png
│   ├── detection_recovery.png
│   └── sor_refinement.png
│
├── results/
├── pyproject.toml
└── README.md
```

---

## Installation

This project uses Python and
[uv](https://docs.astral.sh/uv/) for dependency management.

```bash
git clone <YOUR_REPOSITORY_URL>
cd aicity2026-track6-two-stage-fusion

uv sync
```

---

## Dataset

The AI City Challenge dataset is **not included** in this repository.

Please obtain the dataset through the official AI City Challenge / Hafnia
platform according to the corresponding dataset terms and access policies.

The expected sample dataset structure is:

```text
sample_dataset/eccv-cross-city/
├── data/
├── annotations.jsonl
├── annotations.parquet
└── dataset_info.json
```

The official Sample Dataset is mainly used in this repository for:

- implementation validation;
- local inference testing;
- qualitative visualization;
- prediction / ground-truth matching.

Official quantitative results reported in this README were obtained from the
Hafnia General Leaderboard.

---

## Pretrained Weights

All models were initialized using pretrained weights provided by their
respective implementations.

### RF-DETR Large

RF-DETR training in this project is based on the Hafnia object-detection
training implementation:

https://github.com/milestone-hafnia/trainer-object-detection

### DEIMv2 Large

The DEIMv2 implementation and pretrained initialization are based on:

https://github.com/Intellindust-AI-Lab/DEIMv2

The original third-party pretrained model files are not redistributed in this
repository.

Please obtain the corresponding pretrained weights from their original
repositories according to the respective licenses and usage instructions.

---

## Fine-Tuned Model Checkpoints

The fine-tuned checkpoints used for the official leaderboard experiments are
**not included in this repository due to their large file sizes**.

The models can be reproduced using the training scripts and configurations
provided in this repository.

After training, place the generated checkpoints in a local directory such as:

```text
weights/
├── rfdetr_large_e3.zip
├── rfdetr_large_e10.zip
├── deimv2_large_r640.pth
└── deimv2_large_r800.pth
```

The checkpoint names correspond to:

| Checkpoint | Description |
|---|---|
| `rfdetr_large_e3.zip` | RF-DETR Large, 3 epochs, resolution 704 |
| `rfdetr_large_e10.zip` | RF-DETR Large, 10 epochs, resolution 704; Stage-2 auxiliary model |
| `deimv2_large_r640.pth` | DEIMv2 Large, 3 epochs, resolution 640 |
| `deimv2_large_r800.pth` | DEIMv2 Large, 3 epochs, resolution 800 |

The paths shown above are local-path examples used by the inference commands.
They may be changed according to the user's local environment.

> The `weights/` directory should not be committed to GitHub.
> It is recommended to include it in `.gitignore`.

Example:

```gitignore
weights/
```

---

## Training

Display the available RF-DETR and DEIMv2 training options:

```bash
uv run python scripts/train.py --help
uv run python scripts/train_deimv2.py --help
```

The main configurations used for the final experiments are:

| Model | Epoch | Resolution | Notes |
|---|---:|---:|---|
| RF-DETR Large | 3 | 704 | Batch size 1, gradient accumulation 4 |
| DEIMv2 Large | 3 | 640 | Main DEIMv2 model |
| DEIMv2 Large | 3 | 800 | Resolution-diverse auxiliary stream |
| RF-DETR Large | 10 | 704 | Small-object refinement source |

For RF-DETR, the experiments used:

```text
base learning rate: 5e-5
batch size: 1
gradient accumulation: 4
effective batch size: 4
```

---

## Inference

Before running the fusion pipeline, generate predictions from each individual
model.

### RF-DETR e3

```bash
uv run python inference/inference_rfdetr.py \
  --sample-dataset-path sample_dataset/eccv-cross-city \
  --model-path weights/rfdetr_large_e3.zip \
  --output-dir outputs/rfdetr_e3
```

### RF-DETR e10

```bash
uv run python inference/inference_rfdetr.py \
  --sample-dataset-path sample_dataset/eccv-cross-city \
  --model-path weights/rfdetr_large_e10.zip \
  --output-dir outputs/rfdetr_e10
```

### DEIMv2 r640

```bash
uv run python inference/inference_deimv2.py \
  --sample-dataset-path sample_dataset/eccv-cross-city \
  --checkpoint-path weights/deimv2_large_r640.pth \
  --config-path third_party/DEIMv2/configs/deimv2/aicity_deimv2_dinov3_l.yml \
  --output-dir outputs/deimv2_r640 \
  --threshold 0.05
```

### DEIMv2 r800

```bash
uv run python inference/inference_deimv2.py \
  --sample-dataset-path sample_dataset/eccv-cross-city \
  --checkpoint-path weights/deimv2_large_r800.pth \
  --config-path third_party/DEIMv2/configs/deimv2/aicity_deimv2_dinov3_l.yml \
  --output-dir outputs/deimv2_r800 \
  --threshold 0.05
```

---

## Fusion

### Two-Model WBF

The two-model configuration is included for ablation experiments.

```bash
uv run python fusion/two_model_wbf.py \
  --deim-jsonl outputs/deimv2_r640/annotations.jsonl \
  --rfdetr-jsonl outputs/rfdetr_e3/annotations.jsonl \
  --template-dir outputs/deimv2_r640 \
  --template-parquet outputs/deimv2_r640/annotations.parquet \
  --out-dir outputs/two_model_wbf \
  --method wbf
```

---

### Three-Model WBF

This configuration produces the Stage-1 baseline.

```bash
uv run python fusion/three_model_wbf.py \
  --deim-jsonl outputs/deimv2_r640/annotations.jsonl \
  --rfdetr-jsonl outputs/rfdetr_e3/annotations.jsonl \
  --extra-jsonl outputs/deimv2_r800/annotations.jsonl \
  --extra-source deimv2_r800 \
  --template-dir outputs/deimv2_r640 \
  --template-parquet outputs/deimv2_r640/annotations.parquet \
  --out-dir outputs/three_model_wbf
```

---

### Small-Object Refinement

The Stage-2 SOR module uses RF-DETR e10 only as an auxiliary geometric
refinement source.

```bash
uv run python fusion/small_object_refinement.py \
  --base-jsonl outputs/three_model_wbf/annotations.jsonl \
  --test4-jsonl outputs/rfdetr_e10/annotations.jsonl \
  --r768-jsonl outputs/rfdetr_auxiliary/annotations.jsonl \
  --template-dir outputs/three_model_wbf \
  --template-parquet outputs/three_model_wbf/annotations.parquet \
  --out-dir outputs/final_method \
  --small-area 0.0012 \
  --conf-test4 0.10 \
  --conf-r768 1.10 \
  --match-iou <VERIFY_FINAL_VALUE> \
  --base-weight 1.00 \
  --test4-weight 1.50 \
  --r768-weight 0.00
```

In the final configuration, the additional `r768` branch is disabled:

```text
r768_weight = 0.00
```

Therefore, it does not contribute to the reported final leaderboard result.
The corresponding argument is retained in the script for compatibility with
earlier experiments.

---

## Visualization

The visualization script supports qualitative analysis of:

- single-model detection failures;
- detections recovered by multi-model fusion;
- model-to-model classification differences;
- Stage-1 versus Stage-2 localization;
- ground-truth / prediction matching based on IoU.

```bash
uv run python visualization/visualize_images.py \
  --dataset-path sample_dataset/eccv-cross-city \
  --rfdetr-e3-jsonl outputs/rfdetr_e3/annotations.jsonl \
  --rfdetr-e10-jsonl outputs/rfdetr_e10/annotations.jsonl \
  --deim640-jsonl outputs/deimv2_r640/annotations.jsonl \
  --deim800-jsonl outputs/deimv2_r800/annotations.jsonl \
  --two-model-jsonl outputs/two_model_wbf/annotations.jsonl \
  --three-model-jsonl outputs/three_model_wbf/annotations.jsonl \
  --final-jsonl outputs/final_method/annotations.jsonl \
  --output-dir outputs/qualitative_results
```

---

## Reproducibility Notes

The following points should be considered when reproducing the reported
results:

- the AI City Challenge training and hidden evaluation datasets are not
  redistributed by this repository;
- official pretrained models should be obtained from their original sources;
- fine-tuned checkpoints are not hosted in this repository because of their
  large file sizes;
- the reported quantitative scores were obtained from the official Hafnia
  General Leaderboard;
- sample-dataset evaluation is intended for implementation validation and
  qualitative analysis rather than reproducing hidden-test leaderboard scores;
- the Stage-2 auxiliary detector is used as a coordinate refinement source
  rather than a complete re-detection model;
- the original Stage-1 confidence score is preserved after SOR refinement.

---

## Third-Party Components

This repository uses or adapts components from:

- RF-DETR
- DEIMv2
- Weighted Boxes Fusion
- Hafnia Training-as-a-Service

The original licenses and attribution notices associated with all third-party
components should be preserved.

---

## License

Project-specific code is released under the license included in this
repository.

Third-party components remain subject to their respective licenses.

---

## Paper

**Decoupled Two-Stage Fusion with Scale-Aware Geometric Refinement for
Cross-City Object Detection**

Accepted to the **AI City Challenge Workshop at ECCV 2026**.

The final method achieves **0.4060 mAP** and ranks **7th** on the official
AI City Challenge 2026 Track 6 General Leaderboard.

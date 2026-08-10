# AI City Challenge 2026 Track 6: Two-stage Multi-model Fusion

Implementation and experiment pipeline developed by **Team lyx (Team ID: 315)**
for the **AI City Challenge 2026 Track 6: Cross-City Object Detection**.

The proposed method combines RF-DETR Large and DEIMv2 Large through a
two-stage fusion framework.

* **Official General Leaderboard mAP:** 0.4060
* **Final Rank:** 7
* **Models Used:** RF-DETR Large + DEIMv2 Large

---



## Overview

Cross-city object detection requires models to generalize across different
cities, cameras, viewpoints, object scales, and environmental conditions.

To improve detection performance, this project combines multiple object
detectors with different architectures and input resolutions.

The final method consists of:

1. Three-model Weighted Box Fusion
2. Small-object Refinement using an auxiliary RF-DETR model



## Method

### Stage 1: Three-model Weighted Box Fusion
The first stage combines predictions from:
* RF-DETR Large, epoch 3
* DEIMv2 Large, epoch 3, resolution 640
* DEIMv2 Large, epoch 3, resolution 800

Weighted Box Fusion is used to integrate complementary classification and
localization information from the three models.



### Stage 2: Small-object Refinement
RF-DETR Large, epoch 10 is used as an auxiliary prediction source.
Although this model has lower overall mAP, it provides stronger performance
for small-object detection. Therefore, it is used to refine the coordinates
of small bounding boxes produced by the Stage-1 fusion.



The second stage:
* Refines existing small-object bounding boxes
* Preserves the original base confidence
* Does not perform complete re-detection
* Does not arbitrarily add new bounding boxes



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
├── results/
├── pyproject.toml
└── README.md

```


## Main Results

The following results were obtained from the official Hafnia General Leaderboard.

| Stage   | Method                                    |        mAP |      mAP50 |      mAP75 | mAP<sub>s</sub> |
| ------- | ----------------------------------------- | ---------: | ---------: | ---------: | --------------: |
| Single  | DEIMv2 Large e3 r640                      |     0.3654 |     0.4919 |     0.3752 |          0.0112 |
| 2-model | RF-DETR e3 + DEIMv2 r640 WBF              |     0.3776 |     0.5070 |     0.3895 |          0.0365 |
| 3-model | Three-model WBF                           |     0.3896 |     0.5260 |     0.3992 |          0.0388 |
| Final   | Three-model WBF + Small-object Refinement | **0.4060** | **0.5430** | **0.4140** |      **0.0504** |

The final method improves mAP from 0.3654 to 0.4060 compared with the main single-model baseline.



## Ablation Analysis

Adding RF-DETR e3 to DEIMv2 r640 increases mAP: 0.3654 → 0.3776

Adding DEIMv2 r800 further improves the Three-model WBF result: 0.3776 → 0.3896

Finally, Small-object Refinement improves the result to: 0.3896 → 0.4060



The final stage provides the largest single-stage mAP improvement of 0.0164.

Small-object performance also improves:
| Metric | DEIMv2 e3 r640 | Final Method |
| ------ | -------------: | -----------: |
| mAP_s  |         0.0112 |       0.0504 |
| AR@s   |         0.0551 |       0.1335 |



## Qualitative Results
### Single-model Failure Recovered by Stage-1 WBF
A single model may fail to correctly classify or localize a target, while the Stage-1 Three-model WBF can recover the correct detection.


### Small-object Localization Refinement
The final stage improves the localization accuracy of small objects by adjusting bounding-box coordinates.



## Installation
This project uses Python and uv.

```bash

git clone <YOUR_REPOSITORY_URL>

cd aicity2026-track6-two-stage-fusion

uv sync

```



## Dataset and Model Weights
The AI City Challenge dataset and trained model weights are not included in this repository.

Please prepare the Hafnia dataset in the following format:
```text

sample_dataset/eccv-cross-city/
├── data/
├── annotations.jsonl
├── annotations.parquet
└── dataset_info.json

```

Model checkpoints should be placed in a local folder such as:
```text

weights/
├── rfdetr_large_e3.zip
├── rfdetr_large_e10.zip
├── deimv2_large_r640.pth
└── deimv2_large_r800.pth

```
## Pretrained Weights

All models were initialized from the official pretrained weights provided by their respective repositories.

- RF-DETR Large: initialized from the official RF-DETR pretrained checkpoint.
- DEIMv2 Large: initialized from the official DEIMv2 pretrained checkpoint.

Due to third-party licensing and redistribution considerations, the original
pretrained weights are not redistributed in this repository.

Please download the corresponding pretrained checkpoints from the official repositories:

- RF-DETR: [<OFFICIAL_RFDETR_REPOSITORY>](https://github.com/milestone-hafnia/trainer-object-detection)
- DEIMv2: [<OFFICIAL_DEIMV2_REPOSITORY>](https://github.com/Intellindust-AI-Lab/DEIMv2)


## Training

Display the available training options:
```bash

uv run python scripts/train.py --help

uv run python scripts/train_deimv2.py --help

```

The main model configurations used in this project are:


| Model         | Epoch | Resolution | Notes                              |
| ------------- | ----: | ---------: | ---------------------------------- |
| RF-DETR Large |     3 |        704 | Batch 1, Gradient Accumulation 4   |
| DEIMv2 Large  |     3 |        640 | Main DEIMv2 model                  |
| DEIMv2 Large  |     3 |        800 | Resolution-diverse auxiliary model |
| RF-DETR Large |    10 |          — | Small-object refinement source     |



## Inference

### RF-DETR

```bash

uv run python inference/inference_rfdetr.py \

  --sample-dataset-path sample_dataset/eccv-cross-city \

  --model-path weights/rfdetr_large_e3.zip \

  --output-dir outputs/rfdetr_e3

```



### DEIMv2

```bash

uv run python inference/inference_deimv2.py \

  --sample-dataset-path sample_dataset/eccv-cross-city \

  --checkpoint-path weights/deimv2_large_r640.pth \

  --config-path third_party/DEIMv2/configs/deimv2/aicity_deimv2_dinov3_l.yml \

  --output-dir outputs/deimv2_r640 \

  --threshold 0.05

```



### Two-model WBF

```bash

uv run python fusion/two_model_wbf.py \

  --deim-jsonl outputs/deimv2_r640/annotations.jsonl \

  --rfdetr-jsonl outputs/rfdetr_e3/annotations.jsonl \

  --template-dir outputs/deimv2_r640 \

  --template-parquet outputs/deimv2_r640/annotations.parquet \

  --out-dir outputs/two_model_wbf \

  --method wbf

```

### Three-model WBF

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

### Small-object Refinement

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

  --match-iou 0.50 \

  --base-weight 1.00 \

  --test4-weight 1.50 \

  --r768-weight 0.00

```

## Visualization

The visualization script searches for:

* Single-model failures recovered by Three-model WBF

* Small-object localization improvements

* Four-single-model comparison cases

* Ground Truth and prediction matching based on IoU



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



## Important Notes

* The official Sample Dataset is used for qualitative visualization and implementation validation.

* The official quantitative results reported above are obtained from the Hafnia General Leaderboard.

* A MISS may indicate no prediction, an incorrect class, or an IoU below the evaluation threshold.

* The second-stage refinement primarily improves localization accuracy rather than performing full object re-detection.



## Third-party Components

This repository uses or adapts components from:

* RF-DETR

* DEIMv2

* Weighted Boxes Fusion

* Hafnia Training-as-a-Service

The corresponding third-party licenses and attribution notices should be preserved.



## License

The project-specific code is released under the license included in this

repository. Third-party components remain subject to their respective

licenses.


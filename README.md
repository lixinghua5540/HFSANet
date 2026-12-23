# HFSANet

**HFSANet: Explainable Semantic Decomposition and Alignment for Remote Sensing Visual Grounding**

Xuechen Bai, Xinghua Li*, Jianhao Miao, Huanfeng Shen, Liangpei Zhang

<p align="center">
  <img src="assets/motivation.png" alt="Semantic similarity and referential ambiguity in RSVG" width="86%">
</p>
<p align="center"><em>Remote sensing referring expressions are often highly similar, while the correct target is determined by subtle attribute or spatial cues.</em></p>

## Overview

HFSANet is a **Hierarchical Fine-grained Semantic Alignment Network** for Remote Sensing Visual Grounding (RSVG). It addresses a key issue in remote sensing scenes: visually similar objects and highly overlapping referring expressions make global image-text matching unreliable.

Instead of encoding the whole referring expression into a single sentence-level embedding, HFSANet explicitly decomposes the expression into **target entities**, **attribute descriptions**, and **spatial relations**, and aligns each semantic component with visual evidence through a dedicated reasoning path. The resulting alignment maps are also directly interpretable, providing a clearer view of how the model resolves ambiguous objects.

<p align="center">
  <img src="assets/hfsanet_overview.png" alt="HFSANet architecture" width="82%">
</p>
<p align="center"><em>Overview of HFSANet. The model extracts multi-scale visual features with YOLOv12-m, decomposes the referring expression with the DPD module, aligns Sem/Attr/Geo branches with the MSA module, and fuses text and vision through the VIF module before the grounding head.</em></p>

### Key Modules

- **Visual Feature Extraction.** A YOLOv12-m backbone with a feature pyramid produces multi-scale visual features. The text encoder is a frozen OpenCLIP ViT-L/14, while the visual branch is fine-tuned end-to-end.
- **Dependency-aware Phrase Decomposition (DPD).** spaCy dependency parsing extracts noun phrases (NP), prepositional phrases (PP), and adjective phrases (ADJP). Phrases are categorized by vocabulary matching and assigned semantic weights; phrase representations are encoded by OpenCLIP and enhanced with lightweight 1D convolution residuals.
- **Multi-branch Semantic Alignment (MSA).** Three complementary branches align phrases with visual features in semantic, attribute-aware, and geometric subspaces:
  - **Sem (Semantic):** aligns phrase features with visual regions in a semantic projection subspace.
  - **Attr (Attribute):** augments visual features with geometry/statistics attributes and models appearance-related attributes such as color, size, and shape.
  - **Geo (Geometric):** uses position-aware visual features to model spatial relations.
- **Vision-Language Interaction Fusion (VIF).** Visual tokens attend to decomposed phrase tokens through multi-head cross-attention (MHCA). A Text-guided Feature and Logit Recalibration (TFLR) module further modulates visual features and classification logits using the alignment logits, enhancing semantically consistent responses and suppressing irrelevant ones.
- **Multi-query Inference.** All referring expressions associated with an image are processed jointly. Each query is matched to a distinct candidate box through one-to-one assignment with the Hungarian algorithm, allowing the model to exploit contextual information from multiple queries and resolve query-object competition.
- **Vision-Language Collaborative Optimization (VCO).** Training combines detection loss with heatmap-guided contrastive learning, phrase-guided region alignment, structural dependency consistency, and branch orthogonality regularization.

### Interpretability

The three branches learn distinct semantic preferences: the Sem branch focuses on target categories, the Attr branch responds to appearance characteristics, and the Geo branch captures spatial layouts. This produces explicit semantic-visual responses instead of a single opaque attention map.

<p align="center">
  <img src="assets/semantic_branch_heatmaps.png" alt="Semantic branch response heatmaps" width="92%">
</p>
<p align="center"><em>Semantic, attribute and geometric branch responses for different referring expressions.</em></p>

## Results

Multi-query performance reported in the paper (percentage):

| Dataset | Pr@0.5 | Pr@0.7 | Pr@0.9 | mIoU | cumIoU |
|---|---:|---:|---:|---:|---:|
| DIOR-RSVG | 86.13 | 79.14 | 47.02 | 76.66 | 82.28 |
| OPT-RSVG | 87.87 | 81.92 | 41.98 | 77.26 | 82.04 |
| VRSBench | 89.89 | 81.27 | 37.30 | 77.98 | 82.03 |

The deployed model contains about 147.5M parameters (including the frozen text encoder) and runs at 68.22 GFLOPs on an NVIDIA RTX A5000 at 800×800 input.

### Qualitative Results

<p align="center">
  <img src="assets/result_on_DIOR-RSVG.png" alt="Qualitative comparison on DIOR-RSVG" width="92%">
</p>
<p align="center"><em>Qualitative comparison on DIOR-RSVG. Blue: ground truth (GT); green: correct prediction; red: failed prediction.</em></p>

### Failure Cases

<p align="center">
  <img src="assets/Failure_case.png" alt="Failure case analysis of HFSANet" width="90%">
</p>
<p align="center"><em>Failure cases: (a) localization deviations for large objects with complex geometry; (b) missed detections caused by scale variation and low-resolution targets.</em></p>

## Repository Structure

```text
HFSANet/
├── train.py                      # Training entry point
├── val.py                        # Standalone validation entry point
├── test.py                       # Test / visualization / analysis entry point
├── dataset/
│   ├── utils.py                  # Dataset preparation pipeline
│   ├── voc_object_dataset.py     # VOC-style XML/JSONL dataset construction
│   └── precompute_text_embeddings.py
├── text_encoder/
│   ├── model.py                  # Text-guided detection model
│   ├── trainer.py                # Custom Ultralytics trainer
│   ├── validator.py              # Text-guided validator
│   ├── dataset.py                # Text-guided YOLO dataset
│   ├── embedding_store.py        # Text embedding lookup
│   ├── losses.py                 # Phrase/set/DIoU/dependency losses
│   ├── matching.py               # Query-object matching
│   ├── settings.py               # Text-guidance configuration
│   └── ...
├── lib/general.py                # Shared utilities
├── ultralytics/                  # Bundled and modified YOLOv12/Ultralytics code
├── pretrain_model/               # Visual backbone and trained checkpoints
├── assets/                       # README figures
├── requirements.txt              # Pinned Python environment
└── .gitignore
```

> The repository includes the modified Ultralytics YOLOv12 implementation. Run the scripts from the repository root so that the local `ultralytics/` package is imported.

## Installation

We recommend Python 3.11 with CUDA. The code was tested with PyTorch 2.5.1 + CUDA 12.1, OpenCLIP 3.3.0, and spaCy 3.8.14.

```bash
git clone https://github.com/lixinghua5540/HFSANet.git
cd HFSANet

conda create -n hfsanet python=3.11 -y
conda activate hfsanet

# Install the pinned Python environment
pip install -r requirements.txt
```

If your machine requires a specific CUDA build of PyTorch, install `torch` and `torchvision` from the matching PyTorch index first (for example CUDA 12.1), then run `pip install -r requirements.txt` to install the remaining dependencies. The `en_core_web_sm` spaCy model is included in `requirements.txt`; if it is not installed for any reason, run `python -m spacy download en_core_web_sm`.

`seaborn` and `pycocotools` are optional; they are only needed for some Ultralytics plotting and COCO-style evaluation functionality.

On first use, OpenCLIP downloads the OpenAI ViT-L/14 checkpoint (~0.9 GB). If you are working offline, place the checkpoint in the OpenCLIP cache (`~/.cache/clip/ViT-L-14.pt`) first.

To regenerate `requirements.txt` from an activated Ubuntu/conda environment, run:

```bash
conda activate hfsanet
python -m pip freeze > requirements.txt
```

`pip freeze` exports every package in the environment. If the environment contains extra packages, remove those unrelated to this project, or generate the file from a clean environment that only has the dependencies listed in this README.

## Dataset Format

The default preparation pipeline expects a VOC-style directory:

```text
data/DIOR-RSVG/
├── Annotations/
│   ├── 00001.xml
│   └── ...
├── JPEGImages/                   # or JPGEImages
│   ├── 00001.jpg
│   └── ...
├── train.txt
├── val.txt
└── test.txt
```

Each split file contains one **image ID** per line (e.g. `00001`), matching the XML file name. Each XML file contains the objects, bounding boxes, class names, and referring descriptions:

```xml
<annotation>
  <filename>00001.jpg</filename>
  <size>
    <width>800</width>
    <height>800</height>
  </size>
  <object>
    <name>golffield</name>
    <bndbox>
      <xmin>133</xmin>
      <ymin>237</ymin>
      <xmax>684</xmax>
      <ymax>672</ymax>
    </bndbox>
    <description>A green and brown golf field</description>
  </object>
</annotation>
```

> If your original split files contain object/query IDs rather than image IDs, convert them to image-level split files first, or pass `--data` to use an already prepared dataset.

During the first run, the pipeline builds a prepared dataset and text embeddings:

```text
pre_datasets/DIOR-RSVG_openclip_vit-l-14_openai/
├── data.yaml
├── samples/
│   ├── train_samples.jsonl
│   ├── val_samples.jsonl
│   └── test_samples.jsonl
├── labels/
│   ├── train/
│   ├── val/
│   └── test/
├── train_text_embeddings.pt
├── val_text_embeddings.pt
└── test_text_embeddings.pt      # built on demand by test.py
```

## Usage

All commands below assume that you are in the repository root and that the dataset is placed under `data/`.

### 1. Training

DIOR-RSVG (800×800):

```bash
python train.py \
  --dataset DIOR-RSVG \
  --voc-root data/DIOR-RSVG \
  --prepared-dir pre_datasets/DIOR-RSVG \
  --weights pretrain_model/yolov12m.pt \
  --epochs 150 --batch 16 --imgsz 800 \
  --device 0 --workers 8 \
  --test-list test.txt \
  --text-model-name ViT-L-14 --text-pretrained openai \
  --run-val
```

OPT-RSVG / VRSBench (640×640):

```bash
python train.py \
  --dataset OPT-RSVG \
  --voc-root data/OPT-RSVG \
  --prepared-dir pre_datasets/OPT-RSVG \
  --weights pretrain_model/yolov12m.pt \
  --epochs 150 --batch 16 --imgsz 640 \
  --device 0 --workers 8 \
  --test-list test.txt \
  --text-model-name ViT-L-14 --text-pretrained openai
```

Notes:

- The default experiment name is `<dataset>-<text-model-name>`.
- Training outputs are written to `runs/train/<name>/weights/best.pt` and `last.pt`.
- `--run-val` runs an extra validation after training.
- `--resume` resumes from the latest checkpoint; `--cache` caches images for faster training.
- All text-embedding and text-guidance options are exposed in `python train.py --help`.

### 2. Validation

```bash
python val.py \
  --weights runs/train/DIOR-RSVG-ViT-L-14/weights/best.pt \
  --voc-root data/DIOR-RSVG \
  --prepared-dir pre_datasets/DIOR-RSVG \
  --imgsz 800 --batch 16 --device 0 --workers 8
```

`--eval-mode` controls the postprocessing preset:

- `train-compatible` (default): matches training-time validation settings, `conf=0.001`, `max_det=300`.
- `grounding-top1`: strict top-1 grounding mode, `conf=0.25`, `max_det=1`.

Additional options such as `--conf`, `--iou`, `--max-det`, `--save-json`, and `--skip-embedding-coverage-check` are also supported. Validation outputs are written to `runs/val/<name>/`.

### 3. Testing and Visualization

```bash
python test.py \
  --weights pretrain_model/best-DIOR.pt \
  --voc-root data/DIOR-RSVG \
  --prepared-dir pre_datasets/DIOR-RSVG \
  --split test \
  --imgsz 800 --batch 16 --device 0 --workers 8
```

Useful options:

- `--split {train,val,test}`: split to evaluate.
- `--max-images N`: limit the number of processed images (`0` means all).
- `--max-save-images N`: limit the number of saved visualization images.
- `--max-save-features N`: limit the number of saved feature heatmaps.
- `--save-feature-heatmap` / `--feature-heatmap-source {phrase_logits,alignment_maps}`: control semantic heatmap visualization.
- `--embedding-dir`: explicitly specify the directory containing `*_text_embeddings.pt`.
- `--no-auto-build-split-embedding`: disable automatic generation of a missing split embedding.

Test outputs are written to `runs/test/<name>/`:

```text
runs/test/<name>/
├── metrics_summary.txt
├── metrics_summary.json
├── metrics_overview.jpg
├── pr_curve.jpg
├── pr_points.csv
├── analysis_statistics.csv
├── metrics_by_query_count.csv
├── metrics_by_query_count.txt
├── metrics_by_sentence_length.txt
├── metrics_by_sentence_length_raw.json
├── failed_objects.txt
├── correct_objects.txt
├── vsi_result/                  # per-image grounding visualizations
└── feature_heatmaps/            # semantic/branch feature heatmaps
```

### 4. Using an Existing Prepared Dataset

If you already have a prepared dataset, you can skip dataset reconstruction with `--data`:

```bash
python train.py \
  --data pre_datasets/DIOR-RSVG_openclip_vit-l-14_openai/data.yaml \
  --prepared-dir pre_datasets/DIOR-RSVG_openclip_vit-l-14_openai \
  --weights pretrain_model/yolov12m.pt \
  --epochs 150 --batch 16 --imgsz 800 --device 0 --workers 8
```

For validation and testing, pass the same `--data` path. If the embedding directory is not the one inferred from `--prepared-dir`, specify it explicitly: use `--text-embedding-dir` for `val.py` and `--embedding-dir` for `test.py`.

### 5. Standalone Text Embedding Construction

Text embeddings are built automatically when missing, but they can also be generated separately:

```bash
python dataset/precompute_text_embeddings.py \
  --prepared-dir pre_datasets/DIOR-RSVG_openclip_vit-l-14_openai \
  --splits train,val,test \
  --model-name ViT-L-14 \
  --pretrained openai
```

## Pretrained Weights

The trained HFSANet checkpoints can be downloaded from either of the following sources:

| Source | Link | Extraction code |
|---|---|---|
| Baidu Netdisk | [HFSANet checkpoints](https://pan.baidu.com/s/1UrlAx-onkx2H4alEwZtw3Q?pwd=he5w) | `he5w` |
| Google Drive | [HFSANet checkpoints](https://drive.google.com/drive/folders/1ZFVclRAMH8PQjkJ2YM8OwafjdECJ1QNf?usp=sharing) | — |

After downloading, place the checkpoint files under `pretrain_model/` and keep the file names unchanged. The trained checkpoints are `best-DIOR.pt`, `best-OPT.pt`, `best-VRSBench.pt`, and `best-RRSID.pt`; `yolov12m.pt` is the visual backbone included in this repository for training initialization.

| Weight | Description |
|---|---|
| `pretrain_model/yolov12m.pt` | YOLOv12-m visual backbone for training initialization |
| `pretrain_model/best-DIOR.pt` | Trained HFSANet checkpoint on DIOR-RSVG |
| `pretrain_model/best-OPT.pt` | Trained HFSANet checkpoint on OPT-RSVG |
| `pretrain_model/best-VRSBench.pt` | Trained HFSANet checkpoint on VRSBench |
| `pretrain_model/best-RRSID.pt` | Additional trained HFSANet checkpoint on RRSIS-D |

Use a trained checkpoint directly with `test.py` or `val.py`:

```bash
python test.py \
  --weights pretrain_model/best-DIOR.pt \
  --voc-root data/DIOR-RSVG \
  --prepared-dir pre_datasets/DIOR-RSVG \
  --split test --imgsz 800 --batch 16 --device 0
```

> The `best-*.pt` checkpoints are large. If you are maintaining a copy of this repository, use Git LFS or GitHub Releases for these files, or keep them as external downloads using the links above.

## Acknowledgements

This project is built upon [Ultralytics YOLOv12](https://github.com/sunsmarterjie/yolov12) and [OpenCLIP](https://github.com/mlfoundations/open_clip). The bundled `ultralytics/` directory retains its original AGPL-3.0 license; please follow the corresponding license terms when using or redistributing this code.

## Citation

If you find this work useful, please cite:

Xuechen Bai, Xinghua Li, Jianhao Miao, Huanfeng Shen, Liangpei Zhang. *HFSANet: Explainable Semantic Decomposition and Alignment for Remote Sensing Visual Grounding.*

Citation details will be updated after publication.

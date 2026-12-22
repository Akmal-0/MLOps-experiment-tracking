# PJ1 — Object Detection with YOLO26n & MLflow Experiment Tracking

End-to-end object detection pipeline covering dataset preparation, bounding-box annotation conversion, stratified splitting, model training and comparison, GPU inference benchmarking, and centralized experiment tracking with MLflow (`RET503 — Computer Vision and Deep Learning`).

**Author:** Athaillah Akmal  
**Student ID (NIM):** `4222401044`  
**Program:** Robotics Engineering Technology · Politeknik Negeri Batam  

---

## Dataset Overview

The dataset (`dataset_bbox_split/`) contains **4,476 images** across three balanced object classes:

| Class ID | Class Name | Description |
|---:|---|---|
| `0` | `blue_earth_block` | Blue earth block target |
| `1` | `red_earth_block` | Red earth block target |
| `2` | `sky_block` | Sky block target |

* **Split Distribution:** `3,144` train · `888` validation · `444` test images
* **Dataset Label Fingerprint (SHA-256[:12]):** `B22C2E4BD1EE`
* *Note:* Raw images, split directories, and `.pt` checkpoints are excluded from Git tracking; model weights and evaluation artifacts are archived per run inside MLflow (`mlruns/` & `mlflow.db`).

---

## Pipeline Workflow

1. **Data Preparation & Conversion:**
   * `00_ambil_subset_coco.py` — Extracts a subset from COCO annotations.
   * `01_cek_anotasi.py`, `02_yolo_ke_coco.py`, `03_coco_ke_yolo.py` — Validates and converts bounding-box annotations between YOLO and COCO formats.
   * `05_split_dataset_yolo.py` — Splits the dataset into `train`, `val`, and `test` sets in YOLO format (`dataset_bbox_split/data.yaml`).
2. **Model Training & Experimentation:**
   * `06_latih_bandingkan.py` — Runs baseline and comparison experiments (`E1_pretrained`, `E2_scratch`, `E3_tuning`) with a deterministic seed (`seed=0`, `batch=8`).
   * **Additional Hypothesis Run (`E4_epochs50`):** Trained on `NVIDIA GeForce RTX 4050 Laptop GPU` with a single controlled change from `E1_pretrained` (`epochs` increased from `30` to `50` at `imgsz=416`) to improve convergence without sacrificing inference speed.
3. **Experiment Tracking & GPU Benchmarking:**
   * `08_catat_mlflow.py` — Logs parameters, per-epoch curves, evaluation plots, dataset fingerprint, `weights/best.pt`, and batch-1 GPU FPS/latency benchmarks into MLflow (`sqlite:///mlflow.db`, experiment `pj1-4222401044`).

---

## Experiment Comparison & GPU Benchmark

All four runs were benchmarked under identical conditions on **`NVIDIA GeForce RTX 4050 Laptop GPU`** (`--ukur-fps --device 0`, batch size `1`, `10` warmup iterations, `50` validation images). Using the relative speed threshold of $\ge 80\%$ of the fastest run (`0.80 × 136.9 = 109.5 FPS`), all models pass the GPU batch-1 throughput requirement, while `E4_epochs50` also maintains **2.21× faster pure model inference** (`0.81 ms` vs `1.79 ms`) for edge deployment readiness:

| Run Name | Key Change | `val mAP50` | `val mAP50-95` | Precision | Recall | Pure Val Inf (ms) | GPU FPS (Batch 1) | Latency / p95 (ms) | Status |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `E1_pretrained` | Baseline (`imgsz=416`, `epochs=30`) | `0.9950` | `0.9495` | `0.9974` | `0.9972` | `0.87` | `121.3` | `8.2 / 9.1` | Pass (`88.6%`) |
| `E2_scratch` | `pretrained=False` | `0.9945` | `0.9236` | `0.9948` | `0.9910` | `0.78` | `129.7` | `7.7 / 8.2` | Pass (`94.7%`) |
| `E3_tuning` | `imgsz=640` | `0.9948` | `0.9530` | `0.9928` | `0.9965` | `1.79` | `136.9` | `7.3 / 7.6` | Pass (`100%`, heavier 640px) |
| **`E4_epochs50`** ★ | **`epochs=50` (`imgsz=416`)** | **`0.9997`** | **`0.9509`** | **`0.9939`** | **`0.9932`** | **`0.81`** | **`129.0`** | **`7.8 / 8.2`** | **Champion (`stage=champion`)** |

### Champion Selection (`E4_epochs50`)

* **MLflow Run ID:** `4cef726fc9a04eac868ae63d1de40ca7`
* **Held-out Test Set Evaluation (Single Final Run, 444 images):**
  * `test_mAP50`: **`1.0000`**
  * `test_mAP50-95`: **`0.9497`** *(outperforms `E3_tuning`'s prior PJ1 test score of `0.9410`)*
  * `Precision`: `0.9895` · `Recall`: `0.9978`
  * Per-class `AP50-95`: `blue_earth_block = 0.9842` · `red_earth_block = 0.9465` · `sky_block = 0.9185`
* **Optimal Confidence Threshold:** `0.790` (`F1 = 0.99` from `BoxF1_curve.png`).

---

## Evaluation Artifacts (`E4_epochs50`)

### Training & Validation Curves
![E4_epochs50 Training Results](hasil_praktik/E4_epochs50/results.png)

### Confusion Matrix
![E4_epochs50 Confusion Matrix](hasil_praktik/E4_epochs50/confusion_matrix.png)

### Validation Predictions Sample
![E4_epochs50 Validation Predictions](hasil_praktik/E4_epochs50/val_batch0_pred.jpg)

---

## Reproducing & Viewing in MLflow

```bash
# 1. Log experiments and run GPU FPS benchmark
python 08_catat_mlflow.py --nim 4222401044 --dataset dataset_bbox_split --ukur-fps --device 0 --perangkat "NVIDIA GeForce RTX 4050 Laptop GPU"

# 2. Launch MLflow dashboard (switch to "Model training" mode in UI)
python -m mlflow ui --backend-store-uri sqlite:///mlflow.db
```

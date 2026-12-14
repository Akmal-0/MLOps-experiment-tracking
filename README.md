# PJ1 — Deteksi Objek YOLO26n & MLOps Experiment Tracking

Repositori tugas **RET503 Computer Vision and Deep Learning, Pertemuan 9: “Dari Masalah ke MLOps”**. Proyek ini melanjutkan pipeline deteksi objek PJ1 dengan menambahkan pencatatan eksperimen terpusat menggunakan **MLflow**, pengukuran kecepatan inferensi, dan pemilihan satu model **champion** yang siap dikonversi ke ONNX/TensorRT pada Pertemuan 10.

| | |
|---|---|
| **Mahasiswa** | Athaillah Akmal |
| **NIM** | 4222401044 |
| **Program Studi** | Teknologi Rekayasa Robotika |
| **Institusi** | Politeknik Negeri Batam |
| **Mata Kuliah** | RET503 Computer Vision and Deep Learning |
| **Experiment MLflow** | `pj1-4222401044` |
| **Sidik Jari Dataset** | `B22C2E4BD1EE` |

## Ringkasan Hasil

Empat eksperimen YOLO26n pada dataset tiga kelas blok (`blue_earth_block`, `red_earth_block`, `sky_block`) berhasil dicatat ke MLflow:

| Run | Perubahan | Val mAP50-95 | FPS CPU | Latency | Keputusan |
|---|---|---:|---:|---:|---|
| E1_pretrained | baseline, imgsz 416, 30 epoch | 0,9495 | 54,9 | 18,2 ms | Lolos |
| E2_scratch | `pretrained=False` | 0,9236 | 49,3 | 20,3 ms | Lolos |
| E3_tuning | `imgsz=640` | **0,9530** | 29,6 | 33,8 ms | Gagal batas kecepatan |
| **E4_epochs50** | `epochs=50` | 0,9509 | **55,1** | **18,2 ms** | **Champion** |

**Champion:** `E4_epochs50` (run ID `aadf91f1396a4e11996b11e1303905b6`).

- Val mAP50-95: **0,9509**
- Test mAP50: **1,0000**
- Test mAP50-95: **0,9497**
- FPS CPU: **55,1** (latency 18,2 ms; p95 20,7 ms)
- Confidence threshold dari kurva F1: **0,790** (F1 0,99)

E3 memang memiliki val mAP50-95 tertinggi, tetapi kecepatannya hanya 53,7% dari run tercepat sehingga tidak memenuhi batas kecepatan relatif 80% (44,08 FPS). Champion dipilih berdasarkan akurasi **dan** kelayakan komputasi, bukan akurasi saja.

## Struktur Repositori

```text
.
├── README.md
├── requirements.txt
├── .gitignore
├── .gitattributes
├── docs/
│   ├── materi/                 # PDF materi Pertemuan 9 dan deck pendukung
│   ├── panduan/                # panduan step-by-step MLflow
│   └── laporan/                # laporan final DOCX + aset gambar
│       ├── 4222401044_Athaillah Akmal_Laporan Pertemuan 9_RET503.docx
│       └── assets/
└── PJ1/
    ├── 00_ambil_subset_coco.py
    ├── 01_cek_anotasi.py
    ├── 02_yolo_ke_coco.py
    ├── 03_coco_ke_yolo.py
    ├── 05_split_dataset_yolo.py
    ├── 06_latih_bandingkan.py
    ├── 08_catat_mlflow.py
    ├── dataset_bbox/           # lokal, tidak disertakan
    ├── dataset_bbox_split/     # lokal, tidak disertakan (kecuali data.yaml)
    ├── hasil_praktik/          # artefak E1–E4 (tanpa bobot .pt)
    ├── hasil_praktik_4222401044.csv
    ├── hasil_praktik_4222401044.txt
    ├── mlflow.db               # lokal, dibuat ulang dengan skrip 08
    └── mlruns/                 # lokal, tidak disertakan
```

## Laporan

Laporan lengkap tersedia di:

[`docs/laporan/4222401044_Athaillah Akmal_Laporan Pertemuan 9_RET503.docx`](docs/laporan/4222401044_Athaillah%20Akmal_Laporan%20Pertemuan%209_RET503.docx)

Laporan memuat latar belakang, landasan teori, metodologi, hasil, dokumentasi MLflow, serah terima ke Pertemuan 10, refleksi, dan lampiran perintah reproduksi.

> Catatan: daftar isi memakai field TOC. Jika belum tampil lengkap, buka dokumen di Microsoft Word/LibreOffice dan perbarui field (F9).

## Cara Menjalankan

Semua perintah dijalankan dari folder `PJ1`.

### 1. Environment

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Dataset

Dataset tidak disertakan karena berukuran lebih dari 3 GB. Letakkan dataset dengan struktur berikut:

```text
PJ1/
├── dataset_bbox/          # dataset mentah + classes.txt
└── dataset_bbox_split/    # split YOLO: images/{train,val,test}, labels/{...}, data.yaml
```

`data.yaml` yang disertakan memakai `path: dataset_bbox_split`, sehingga perintah harus dijalankan dari folder `PJ1`.

### 3. Latih dan bandingkan E1–E3

```bash
python 06_latih_bandingkan.py \
  --nim 4222401044 \
  --nama "Athaillah Akmal" \
  --data dataset_bbox_split/data.yaml \
  --epochs 30 --imgsz 416 --batch 8
```

### 4. Catat ke MLflow dan ukur FPS

```bash
python 08_catat_mlflow.py \
  --nim 4222401044 \
  --dataset dataset_bbox_split \
  --ukur-fps \
  --champion E4_epochs50
```

Perintah ini mencatat seluruh folder di `hasil_praktik/` tanpa melatih ulang, mengukur latency/FPS pada CPU, dan menandai `stage=champion` pada E4.

### 5. Buka dashboard

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Buka <http://127.0.0.1:5000>, pilih mode **Model training**, lalu buka experiment `pj1-4222401044`.

## Data, Bobot, dan Artefak

- **Dataset** (`dataset_bbox/`, `dataset_bbox_split/`) tidak disertakan karena ukurannya besar.
- **Bobot model** (`*.pt`, `weights/`) tidak disertakan di Git. `yolo26n.pt` akan diunduh otomatis oleh Ultralytics; `best.pt` tersedia lokal dan dapat diunggah melalui Git LFS atau GitHub Release bila diperlukan.
- **MLflow database** (`mlflow.db`) dan folder `mlruns/` tidak disertakan. Keduanya dibuat ulang dengan `08_catat_mlflow.py`.
- **Artefak ringan** (args.yaml, results.csv, results.png, kurva, confusion matrix) disertakan di `PJ1/hasil_praktik/`.

Checksum champion `best.pt`:

```text
SHA-256: f45a82f65361cf46c6017b81e9bd50bb89e03f1412f0c100365543c3390968ff
```

## Materi

- [`docs/materi/Pertemuan 9 — Dari Masalah ke MLOps (1).pdf`](docs/materi/Pertemuan%209%20—%20Dari%20Masalah%20ke%20MLOps%20(1).pdf)
- [`docs/materi/Materi Pertemuan 9 — MLOps Experiment Tracking dan Manajemen Artefak.pdf`](docs/materi/Materi%20Pertemuan%209%20—%20MLOps%20Experiment%20Tracking%20dan%20Manajemen%20Artefak.pdf)
- [`docs/panduan/Panduan Step-by-Step MLflow — Praktik Pertemuan 9.docx`](docs/panduan/Panduan%20Step-by-Step%20MLflow%20—%20Praktik%20Pertemuan%209.docx)

## Referensi

1. Tim Pengampu RET503. (2026). *Pertemuan 9 — Dari Masalah ke MLOps*. Politeknik Negeri Batam.
2. Tim Pengampu RET503. (2026). *Materi Pertemuan 9 — MLOps: Experiment Tracking dan Manajemen Artefak*.
3. Tim Pengampu RET503. (2026). *Panduan Step-by-Step MLflow — Praktik Pertemuan 9*.
4. [MLflow Documentation](https://mlflow.org/docs/latest/)
5. [Ultralytics YOLO Documentation](https://docs.ultralytics.com/)

---

Dibuat untuk keperluan akademik RET503 · Politeknik Negeri Batam · 2026.

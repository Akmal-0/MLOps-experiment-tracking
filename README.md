# PJ1 — MLOps Experiment Tracking dengan MLflow

Tugas **RET503 Computer Vision and Deep Learning, Pertemuan 9: “Dari Masalah ke MLOps”**. Proyek ini melanjutkan pipeline deteksi objek PJ1 dengan mencatat seluruh eksperimen ke **MLflow**, mengukur kecepatan inferensi, dan menetapkan satu model **champion** yang siap dikonversi ke ONNX/TensorRT pada Pertemuan 10.

| | |
|---|---|
| **Mahasiswa** | Athaillah Akmal |
| **NIM** | 4222401044 |
| **Program Studi** | Teknologi Rekayasa Robotika |
| **Institusi** | Politeknik Negeri Batam |
| **Mata Kuliah** | RET503 Computer Vision and Deep Learning |
| **Experiment MLflow** | `pj1-4222401044` |
| **Sidik Jari Dataset** | `B22C2E4BD1EE` |

## Hasil

Empat eksperimen YOLO26n pada dataset tiga kelas blok (`blue_earth_block`, `red_earth_block`, `sky_block`):

| Run | Perubahan | Val mAP50-95 | FPS CPU | Latency | Keputusan |
|---|---|---:|---:|---:|---|
| E1_pretrained | baseline, imgsz 416, 30 epoch | 0,9495 | 54,9 | 18,2 ms | Lolos |
| E2_scratch | `pretrained=False` | 0,9236 | 49,3 | 20,3 ms | Lolos |
| E3_tuning | `imgsz=640` | **0,9530** | 29,6 | 33,8 ms | Gagal batas kecepatan |
| **E4_epochs50** | `epochs=50` | 0,9509 | **55,1** | **18,2 ms** | **Champion** |

**Champion:** `E4_epochs50` (run ID `aadf91f1396a4e11996b11e1303905b6`)

- Val mAP50-95: **0,9509**
- Test mAP50: **1,0000**
- Test mAP50-95: **0,9497**
- FPS CPU: **55,1** (latency 18,2 ms; p95 20,7 ms)
- Confidence threshold dari kurva F1: **0,790** (F1 0,99)

E3 memiliki val mAP50-95 tertinggi, tetapi kecepatannya hanya 53,7% dari run tercepat sehingga tidak memenuhi batas relatif 80% (44,08 FPS). Champion dipilih berdasarkan akurasi **dan** kelayakan komputasi.

## Struktur Repositori

```text
.
├── README.md
├── requirements.txt
├── .gitignore
├── .gitattributes
├── docs/laporan/
│   ├── 4222401044_Athaillah Akmal_Laporan Pertemuan 9_RET503.docx
│   ├── 4222401044_Athaillah Akmal_Laporan Pertemuan 9_RET503.pdf
│   └── lampiran_mlflow.png          # 10 tangkapan layar MLflow, satu lembar
└── PJ1/
    ├── README.md
    ├── 00_ambil_subset_coco.py … 08_catat_mlflow.py
    ├── dataset_bbox/classes.txt
    ├── dataset_bbox_split/data.yaml
    ├── hasil_praktik_4222401044.csv
    ├── hasil_praktik_4222401044.txt
    └── hasil_praktik/
        ├── E1_pretrained/  args.yaml, results.csv
        ├── E2_scratch/     args.yaml, results.csv
        ├── E3_tuning/      args.yaml, results.csv
        └── E4_epochs50/    args.yaml, results.csv, results.png,
                            BoxF1_curve.png, BoxPR_curve.png,
                            confusion_matrix.png
```

Dataset, bobot model, dan basis data MLflow tidak disertakan karena berukuran besar.

## Laporan

- [`docs/laporan/4222401044_Athaillah Akmal_Laporan Pertemuan 9_RET503.docx`](docs/laporan/4222401044_Athaillah%20Akmal_Laporan%20Pertemuan%209_RET503.docx)
- [`docs/laporan/4222401044_Athaillah Akmal_Laporan Pertemuan 9_RET503.pdf`](docs/laporan/4222401044_Athaillah%20Akmal_Laporan%20Pertemuan%209_RET503.pdf)
- [`docs/laporan/lampiran_mlflow.png`](docs/laporan/lampiran_mlflow.png)

Daftar isi memakai field TOC Word. Jika dokumen diubah, perbarui dengan **F9**.

## Cara Menjalankan

Semua perintah dijalankan dari folder `PJ1`.

```bash
# 1. Environment
python3 -m venv .venv
source .venv/bin/activate
pip install -r ../requirements.txt

# 2. Dataset (tidak disertakan; letakkan di PJ1/)
#    dataset_bbox/          dataset mentah + classes.txt
#    dataset_bbox_split/    images/{train,val,test}, labels/{...}, data.yaml

# 3. Latih dan bandingkan E1–E3
python 06_latih_bandingkan.py --nim 4222401044 --nama "Athaillah Akmal" \
  --data dataset_bbox_split/data.yaml --epochs 30 --imgsz 416 --batch 8

# 4. Catat ke MLflow, ukur FPS, tandai champion
python 08_catat_mlflow.py --nim 4222401044 --dataset dataset_bbox_split \
  --ukur-fps --champion E4_epochs50

# 5. Buka dashboard
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Dashboard: <http://127.0.0.1:5000> → mode **Model training** → experiment `pj1-4222401044`.

## Data dan Bobot

- `dataset_bbox/` dan `dataset_bbox_split/` (kecuali `data.yaml`) tidak disertakan.
- `*.pt` tidak disertakan. `yolo26n.pt` diunduh otomatis oleh Ultralytics; `best.pt` champion tersimpan lokal dan sebagai artefak MLflow.
- `mlflow.db`, `mlruns/`, dan `runs/` tidak disertakan; dibuat ulang dengan `08_catat_mlflow.py`.

Checksum champion `best.pt`:

```text
SHA-256: f45a82f65361cf46c6017b81e9bd50bb89e03f1412f0c100365543c3390968ff
```

## Referensi

1. Tim Pengampu RET503. (2026). *Pertemuan 9 — Dari Masalah ke MLOps*. Politeknik Negeri Batam.
2. Tim Pengampu RET503. (2026). *Materi Pertemuan 9 — MLOps: Experiment Tracking dan Manajemen Artefak*.
3. Tim Pengampu RET503. (2026). *Panduan Step-by-Step MLflow — Praktik Pertemuan 9*.
4. [MLflow Documentation](https://mlflow.org/docs/latest/)
5. [Ultralytics YOLO Documentation](https://docs.ultralytics.com/)

---

RET503 · Politeknik Negeri Batam · 2026

# PJ1 — Deteksi Objek YOLO26n dengan MLflow

Alur deteksi objek: menyiapkan anotasi *bounding box*, membagi dataset, melatih dan membandingkan model, mencatat eksperimen ke MLflow, mengukur kecepatan inferensi, lalu memilih satu model **champion** yang siap dikonversi ke ONNX/TensorRT.

**Nama:** Athaillah Akmal · **NIM:** 4222401044  
**Mata kuliah:** RET503 Computer Vision and Deep Learning  
**Experiment MLflow:** `pj1-4222401044`

## Kelas Objek

| Class ID | Nama |
|---:|---|
| 0 | `blue_earth_block` |
| 1 | `red_earth_block` |
| 2 | `sky_block` |

Dataset gambar dan salinan split disimpan lokal dan tidak dimasukkan ke Git.

## Struktur Folder

```text
PJ1/
├── 00_ambil_subset_coco.py      # ambil subset data, COCO -> YOLO
├── 01_cek_anotasi.py            # validasi label + cek visual bounding box
├── 02_yolo_ke_coco.py           # konversi YOLO -> COCO JSON
├── 03_coco_ke_yolo.py           # konversi COCO JSON -> YOLO
├── 05_split_dataset_yolo.py     # split train/val/test per kelas
├── 06_latih_bandingkan.py       # latih E1–E3, pilih, uji test sekali
├── 08_catat_mlflow.py           # catat run ke MLflow + benchmark FPS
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

## Alur Pengerjaan

1. `00_ambil_subset_coco.py` mengambil subset data COCO dan mengubah anotasi ke format YOLO.
2. `01_cek_anotasi.py`, `02_yolo_ke_coco.py`, `03_coco_ke_yolo.py` memeriksa serta mengonversi anotasi.
3. `05_split_dataset_yolo.py` membagi data 70:10:20 per kelas dengan *guard* dua frame di setiap batas split.
4. `06_latih_bandingkan.py` menjalankan tiga eksperimen: E1 pretrained (`imgsz=416`, 30 epoch), E2 scratch (`pretrained=False`), E3 tuning (`imgsz=640`).
5. E4 ditambahkan pada Pertemuan 9: pretrained dengan `epochs=50`, tetap `imgsz=416`.
6. `08_catat_mlflow.py` mencatat seluruh run ke MLflow **tanpa melatih ulang**, mengukur FPS/latency di CPU, menyimpan artefak, dan menandai champion.

## Hasil

Dataset: **3.144 train / 888 validation / 444 test** gambar, tiga kelas, sidik jari label **B22C2E4BD1EE**.

| Run | Perubahan | Val mAP50 | Val mAP50-95 | P | R | FPS CPU | Latency | Status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| E1_pretrained | baseline | 0,9950 | 0,9495 | 0,9974 | 0,9972 | 54,9 | 18,2 ms | Lolos (99,6%) |
| E2_scratch | `pretrained=False` | 0,9945 | 0,9236 | 0,9948 | 0,9910 | 49,3 | 20,3 ms | Lolos (89,5%) |
| E3_tuning | `imgsz=640` | 0,9948 | **0,9530** | 0,9928 | 0,9965 | 29,6 | 33,8 ms | Gagal (53,7%) |
| **E4_epochs50** | `epochs=50` | 0,9997 | 0,9509 | 0,9939 | 0,9932 | **55,1** | **18,2 ms** | **Champion** |

**Champion:** `E4_epochs50` · **Run ID:** `aadf91f1396a4e11996b11e1303905b6`

Evaluasi champion pada data test (sekali saja):

- Test mAP50: **1,0000** · Test mAP50-95: **0,9497**
- Precision: **0,9894** · Recall: **0,9979**
- AP50-95 per kelas: `blue_earth_block` 0,9842 · `red_earth_block` 0,9467 · `sky_block` 0,9185
- Confidence threshold dari kurva F1: **0,790** (F1 0,99)

### Mengapa E3 tidak dipilih?

E3 memiliki val mAP50-95 tertinggi (0,9530), tetapi hanya mencapai **29,6 FPS** (33,8 ms) atau **53,7%** dari run tercepat. Batas kecepatan relatif adalah minimal **80%** dari FPS tercepat (0,80 × 55,1 = **44,08 FPS**). E4 hanya lebih rendah 0,0021 pada mAP50-95, tetapi mencapai **55,1 FPS**. Selisih akurasi yang sangat kecil tidak sebanding dengan penurunan kecepatan hampir dua kali lipat.

## Menjalankan Ulang

Dari folder `PJ1`:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r ../requirements.txt

python 06_latih_bandingkan.py --nim 4222401044 --nama "Athaillah Akmal" \
  --data dataset_bbox_split/data.yaml --epochs 30 --imgsz 416 --batch 8

python 08_catat_mlflow.py --nim 4222401044 --dataset dataset_bbox_split \
  --ukur-fps --champion E4_epochs50

mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Dashboard: <http://127.0.0.1:5000> → mode **Model training** → experiment `pj1-4222401044`.

## Artefak

- `hasil_praktik/<run>/args.yaml` — konfigurasi pelatihan.
- `hasil_praktik/<run>/results.csv` — metrik per epoch.
- `hasil_praktik/E4_epochs50/results.png` — kurva training/validasi champion.
- `hasil_praktik/E4_epochs50/BoxF1_curve.png`, `BoxPR_curve.png`, `confusion_matrix.png` — evaluasi champion.
- `hasil_praktik_4222401044.csv` dan `.txt` — ringkasan seluruh run.

Checksum champion `best.pt`:

```text
SHA-256: f45a82f65361cf46c6017b81e9bd50bb89e03f1412f0c100365543c3390968ff
```

## Catatan Dataset dan Bobot

- Dataset `dataset_bbox/` dan `dataset_bbox_split/` tidak disertakan; hanya `classes.txt` dan `data.yaml` yang ikut.
- `yolo26n.pt` diunduh otomatis oleh Ultralytics.
- `best.pt` tidak disertakan di Git; tersedia lokal dan sebagai artefak MLflow. Gunakan Git LFS atau GitHub Release bila perlu.
- `mlflow.db`, `mlruns/`, dan `runs/` tidak disertakan.

## Laporan

Laporan lengkap ada di [`../docs/laporan/`](../docs/laporan/).

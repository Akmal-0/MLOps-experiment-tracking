# PJ1 — Deteksi Objek YOLO26n dengan MLflow

Proyek ini mengerjakan alur deteksi objek: menyiapkan anotasi *bounding box*, membagi dataset, melatih dan membandingkan model, mencatat eksperimen ke MLflow, mengukur kecepatan inferensi, lalu memilih satu model **champion** yang siap dikonversi ke ONNX/TensorRT.

**Nama:** Athaillah Akmal  
**NIM:** 4222401044  
**Mata kuliah:** RET503 Computer Vision and Deep Learning  
**Experiment MLflow:** `pj1-4222401044`

## Kelas Objek

Dataset memiliki tiga kelas:

| Class ID | Nama |
|---:|---|
| 0 | `blue_earth_block` |
| 1 | `red_earth_block` |
| 2 | `sky_block` |

Dataset gambar dan salinan split disimpan lokal dan tidak dimasukkan ke Git. Skrip pemrosesan, konfigurasi `data.yaml`, ringkasan metrik, dan artefak evaluasi tetap tersedia di repositori.

## Struktur Folder

```text
PJ1/
├── 00_ambil_subset_coco.py      # ambil subset data dan konversi COCO -> YOLO
├── 01_cek_anotasi.py            # validasi label + cek visual bounding box
├── 02_yolo_ke_coco.py           # konversi YOLO -> COCO JSON
├── 03_coco_ke_yolo.py           # konversi COCO JSON -> YOLO
├── 05_split_dataset_yolo.py     # split train/val/test per kelas
├── 06_latih_bandingkan.py       # latih E1–E3, pilih, uji test sekali
├── 08_catat_mlflow.py           # catat run ke MLflow + benchmark FPS
├── dataset_bbox/                # lokal, tidak disertakan
├── dataset_bbox_split/          # lokal; data.yaml disertakan
├── hasil_praktik/               # E1–E4: args.yaml, CSV, kurva, confusion matrix
├── hasil_praktik_4222401044.csv
├── hasil_praktik_4222401044.txt
├── mlflow.db                    # lokal, dibuat ulang dengan skrip 08
└── mlruns/                      # lokal, tidak disertakan
```

## Alur Pengerjaan

1. `00_ambil_subset_coco.py` mengambil subset data COCO dan mengubah anotasi ke format YOLO.
2. `01_cek_anotasi.py`, `02_yolo_ke_coco.py`, dan `03_coco_ke_yolo.py` memeriksa serta mengonversi anotasi.
3. `05_split_dataset_yolo.py` membagi data ke train, validation, dan test dalam format YOLO dengan proporsi 70:10:20 per kelas dan *guard* dua frame di setiap batas split.
4. `06_latih_bandingkan.py` menjalankan tiga eksperimen dengan konfigurasi dasar yang sama:
   - **E1 — pretrained:** baseline bobot pretrained COCO, `imgsz=416`, 30 epoch.
   - **E2 — scratch:** model dilatih dari bobot acak tanpa *transfer learning*.
   - **E3 — tuning:** baseline pretrained dengan `imgsz=640`.
5. E4 ditambahkan sebagai eksperimen lanjutan Pertemuan 9:
   - **E4 — epochs50:** baseline pretrained dengan `epochs=50`, tetap `imgsz=416`.
6. `08_catat_mlflow.py` mencatat seluruh run ke MLflow **tanpa melatih ulang**, mengukur FPS/latency di CPU, dan menyimpan artefak.

## Hasil

Dataset: **3.144 train / 888 validation / 444 test** gambar, tiga kelas, sidik jari label **B22C2E4BD1EE**.

| Run | Perubahan | Val mAP50 | Val mAP50-95 | P | R | FPS CPU | Latency | Status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| E1_pretrained | baseline | 0,9950 | 0,9495 | 0,9974 | 0,9972 | 54,9 | 18,2 ms | Lolos (99,6%) |
| E2_scratch | `pretrained=False` | 0,9945 | 0,9236 | 0,9948 | 0,9910 | 49,3 | 20,3 ms | Lolos (89,5%) |
| E3_tuning | `imgsz=640` | 0,9948 | **0,9530** | 0,9928 | 0,9965 | 29,6 | 33,8 ms | Gagal (53,7%) |
| **E4_epochs50** | `epochs=50` | 0,9997 | 0,9509 | 0,9939 | 0,9932 | **55,1** | **18,2 ms** | **Champion** |

**Champion:** `E4_epochs50`  
**Run ID:** `aadf91f1396a4e11996b11e1303905b6`

Evaluasi champion pada data test (sekali saja):

- Test mAP50: **1,0000**
- Test mAP50-95: **0,9497**
- Precision: **0,9894**
- Recall: **0,9979**
- AP50-95 per kelas: `blue_earth_block` 0,9842 · `red_earth_block` 0,9467 · `sky_block` 0,9185
- Confidence threshold dari kurva F1: **0,790** (F1 0,99)

### Mengapa E3 Tidak Dipilih?

E3 memiliki val mAP50-95 tertinggi (0,9530), tetapi hanya mencapai **29,6 FPS** (33,8 ms) atau **53,7%** dari run tercepat. Batas kecepatan relatif yang dipakai adalah minimal **80%** dari FPS tercepat (0,80 × 55,1 = **44,08 FPS**). E4 hanya lebih rendah 0,0021 pada mAP50-95, tetapi tetap mencapai **55,1 FPS**. Dalam konteks robot, selisih akurasi yang sangat kecil tidak sebanding dengan penurunan kecepatan hampir dua kali lipat.

## Menjalankan Ulang

Dari folder `PJ1`:

```bash
# 1. Environment
python3 -m venv .venv
source .venv/bin/activate
pip install -r ../requirements.txt

# 2. Latih dan bandingkan E1–E3
python 06_latih_bandingkan.py \
  --nim 4222401044 \
  --nama "Athaillah Akmal" \
  --data dataset_bbox_split/data.yaml \
  --epochs 30 --imgsz 416 --batch 8

# 3. Catat ke MLflow, ukur FPS, tandai champion
python 08_catat_mlflow.py \
  --nim 4222401044 \
  --dataset dataset_bbox_split \
  --ukur-fps \
  --champion E4_epochs50

# 4. Buka dashboard
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Dashboard tersedia di <http://127.0.0.1:5000>. Pilih mode **Model training**, lalu buka experiment `pj1-4222401044`.

## Artefak

- `hasil_praktik/<run>/args.yaml` — konfigurasi pelatihan.
- `hasil_praktik/<run>/results.csv` — metrik per epoch.
- `hasil_praktik/<run>/results.png` — kurva training/validasi.
- `hasil_praktik/<run>/BoxF1_curve.png`, `BoxPR_curve.png`, `confusion_matrix.png` — evaluasi.
- `hasil_praktik/<run>/weights/best.pt` — bobot lokal; **tidak disertakan di Git**.
- `hasil_praktik_4222401044.csv` dan `.txt` — ringkasan seluruh run.

Checksum champion `best.pt`:

```text
SHA-256: f45a82f65361cf46c6017b81e9bd50bb89e03f1412f0c100365543c3390968ff
```

## Catatan Dataset dan Bobot

- Dataset `dataset_bbox/` dan `dataset_bbox_split/` berukuran lebih dari 3 GB sehingga tidak disertakan. Hanya `dataset_bbox_split/data.yaml` yang ikut di repositori sebagai konfigurasi.
- `yolo26n.pt` akan diunduh otomatis oleh Ultralytics saat pertama kali dipakai.
- `best.pt` tidak disertakan di Git. Untuk Pertemuan 10, bobot tersedia di artefak MLflow dan salinan lokal; jika perlu di repositori, gunakan Git LFS atau GitHub Release.
- `mlflow.db` dan `mlruns/` tidak disertakan; keduanya dibuat ulang dengan `08_catat_mlflow.py`.

## Laporan

Laporan lengkap Pertemuan 9 tersedia di [`../docs/laporan/`](../docs/laporan/).

# Dokumentasi Proyek Counting Nuts Menggunakan YOLOv8

## 📋 Overview Proyek

Proyek ini bertujuan untuk membangun sistem deteksi dan penghitungan objek mur/baut (nuts) yang bergerak di atas conveyor belt menggunakan model **YOLOv8**. Notebook ini menggunakan Ultralytics dan OpenCV untuk implementasi computer vision, dengan setiap langkah dijelaskan secara detail agar mudah dipahami oleh pemula maupun praktisi machine learning.

---

## 📊 Dataset

### Sumber Dataset

Dataset yang digunakan dalam proyek ini berasal dari **Kaggle**:

- **Nama Dataset**: Video Factory Conveyor
- **Link**: [Kaggle Dataset](https://www.kaggle.com/datasets/piyushdubey490/video-factory-conveyor)
- **Author**: piyushdubey490
- **Format**: Video MP4 rekaman conveyor belt pabrik

### Struktur Dataset

Setelah diunduh dan dipindahkan, struktur folder dataset:

```
nuts_dataset/
├── WhatsApp Video 2023-04-25 at 10.00.20 AM.mp4   # Video sumber
└── images/                                         # Frame hasil ekstraksi
    ├── frame_00000.jpg
    ├── frame_00010.jpg
    └── ...
```

Setelah diunduh dari Roboflow (sudah dianotasi), struktur dataset YOLOv8:

```
nuts-counting-1/
├── data.yaml          # Konfigurasi dataset (path, kelas, dll.)
├── train/
│   ├── images/        # Gambar untuk training
│   └── labels/        # Anotasi bounding box format YOLO
├── valid/
│   ├── images/
│   └── labels/
└── test/
    ├── images/
    └── labels/
```

---

## 🛠️ Teknologi dan Library

| Library | Fungsi |
|---------|--------|
| ultralytics | Framework YOLOv8 untuk deteksi objek, tracking, dan counting |
| OpenCV (cv2) | Pemrosesan video frame per frame dan rendering visual |
| kagglehub | Mengunduh dataset langsung dari Kaggle |
| roboflow | Mengunduh dataset yang sudah dianotasi dari Roboflow |
| matplotlib + PIL | Visualisasi gambar sampel dataset |
| PyYAML | Membaca file konfigurasi data.yaml |
| os + shutil | Manajemen file dan direktori |

---

## 📝 Penjelasan Setiap Cell Notebook

### Cell 1–2: Import Library

Cell pembuka mengimpor semua library yang dibutuhkan sepanjang notebook sekaligus, sehingga tidak perlu mengimpor ulang di setiap cell.

```python
import os, cv2, yaml, random, shutil
import matplotlib.pyplot as plt
from PIL import Image
from IPython.display import Image as IPImage, display
```

**Penjelasan**: Library dikelompokkan dan diimpor di awal agar lebih rapi dan mudah dilacak dependensinya.

---

### Cell 3–4: Inisialisasi Direktori

Menentukan path direktori utama proyek. Semua path lain (dataset, video, model) diturunkan dari satu variabel ini agar mudah diubah jika lokasi proyek berpindah.

```python
dir = "D:\\All Projects\\YOLO-Counting-Nuts"

VIDEO_PATH = os.path.join(dir, "nuts_dataset", "WhatsApp Video 2023-04-25 at 10.00.20 AM.mp4")
MODEL_PATH = os.path.join("runs", "detect", "nuts-counting", "weights", "best.pt")
```

**Penjelasan**: Memusatkan konfigurasi path di satu tempat menghindari kesalahan path yang tersebar di banyak cell.

> ⚠️ **Sesuaikan** nilai `dir` dengan lokasi folder proyek di perangkat Anda.

---

### Cell 5–7: Unduh Dataset dari Kaggle

Mengunduh dataset video conveyor belt dari Kaggle menggunakan `kagglehub`, lalu memindahkannya ke folder proyek.

```python
import kagglehub

kaggle_path = kagglehub.dataset_download("piyushdubey490/video-factory-conveyor")
shutil.copytree(kaggle_path, DATASET_DIR)
```

**Penjelasan**: Pengecekan `os.path.exists(dst)` dilakukan sebelum menyalin agar tidak terjadi duplikasi jika cell dijalankan ulang.

> 💡 Pastikan kredensial Kaggle (`kaggle.json`) sudah dikonfigurasi. Lihat: https://www.kaggle.com/docs/api

---

### Cell 8–9: Ekstrak Frame dari Video

Video diekstrak menjadi gambar JPG per-frame untuk keperluan anotasi manual di Roboflow. Tidak semua frame disimpan — hanya 1 dari setiap 10 frame — untuk menghindari gambar yang terlalu mirip satu sama lain.

```python
INTERVAL_FRAME = 10  # Ambil 1 frame setiap N frame

if frame_ke % INTERVAL_FRAME == 0:
    cv2.imwrite(f"frame_{frame_ke:05d}.jpg", frame)
```

**Parameter penting**:
- `INTERVAL_FRAME` — semakin kecil nilainya, semakin banyak gambar yang dihasilkan
- `frame_{frame_ke:05d}.jpg` — format penamaan dengan zero-padding 5 digit agar urutan file tetap benar

---

### Cell 10–11: Anotasi Dataset di Roboflow

Setelah frame diekstrak, gambar diunggah ke Roboflow untuk proses anotasi (pemberian label bounding box) secara manual.

**Langkah-langkah anotasi di Roboflow:**
1. Buka [app.roboflow.com](https://app.roboflow.com/) dan buat project baru
2. Unggah semua gambar dari folder `images/`
3. Gambar bounding box di sekitar setiap objek mur/baut (kelas: `nut`)
4. Bagi dataset menjadi Train / Validation / Test
5. Generate dataset dalam format **YOLOv8**
6. Salin API key untuk digunakan pada cell berikutnya

---

### Cell 12–13: Unduh Dataset dari Roboflow

Mengunduh dataset yang sudah dianotasi dalam format YOLOv8 langsung dari Roboflow menggunakan API.

```python
from roboflow import Roboflow

rf      = Roboflow(api_key="YOUR_API_KEY")
project = rf.workspace("dhelas-workspace").project("nuts-counting")
dataset = project.version(1).download("yolov8")
```

> ⚠️ **API key bersifat rahasia.** Jangan bagikan atau commit ke repository publik.

---

### Cell 14–15: Eksplorasi Dataset

Membaca file `data.yaml` untuk menampilkan ringkasan dataset: jumlah kelas, nama kelas, dan jumlah gambar di setiap split.

```python
with open("data.yaml", "r") as f:
    data_config = yaml.safe_load(f)

print(data_config['nc'])      # Jumlah kelas
print(data_config['names'])   # Nama kelas
```

**Output yang diharapkan**:
- `nc`: 1 (hanya satu kelas: `nut`)
- `names`: `['nut']`
- Jumlah gambar train / valid / test

---

### Cell 16–17: Visualisasi Sampel Gambar

Menampilkan 6 gambar acak dari dataset training menggunakan matplotlib untuk memverifikasi bahwa gambar sudah terunggah dan terbaca dengan benar.

```python
sample_images = random.sample(os.listdir(train_img_dir), 6)
fig, axes = plt.subplots(2, 3, figsize=(15, 10))
```

**Catatan**: Gambar juga disimpan ke `images/sample_image.png` untuk referensi.

---

### Cell 18–20: Training Model YOLOv8

Melatih model YOLOv8 menggunakan dataset yang sudah dianotasi. Model yang digunakan adalah `yolov8n.pt` (nano) — yang paling ringan, cocok untuk CPU.

```python
model = YOLO("yolov8n.pt")

model.train(
    data     = "nuts-counting-1/data.yaml",
    epochs   = 100,   # Jumlah iterasi pelatihan
    imgsz    = 512,   # Ukuran gambar input (piksel)
    batch    = 16,    # Jumlah gambar per batch
    name     = "nuts-counting",
    patience = 10,    # Early stopping
    device   = "cpu"
)
```

**Pilihan ukuran model YOLOv8:**

| Model | Kecepatan | Akurasi | Cocok untuk |
|-------|-----------|---------|-------------|
| `yolov8n.pt` | Tercepat | Terendah | Perangkat terbatas / prototipe |
| `yolov8s.pt` | Cepat | Cukup | Edge device |
| `yolov8m.pt` | Sedang | Baik | Keseimbangan speed & akurasi |
| `yolov8l.pt` | Lambat | Tinggi | Server / GPU |

**Parameter training penting:**
- `epochs` — jumlah iterasi pelatihan penuh. Lebih banyak = lebih akurat, tapi lebih lama
- `imgsz` — ukuran input gambar. Lebih besar = lebih detail, tapi lebih lambat dan butuh lebih banyak RAM
- `batch` — jumlah gambar per iterasi. Sesuaikan dengan RAM perangkat
- `patience` — early stopping: berhenti otomatis jika tidak ada peningkatan setelah N epoch

---

### Cell 21–24: Evaluasi dan Metrik Model

Mengukur performa model menggunakan data validasi dan menampilkan grafik hasil training serta confusion matrix.

```python
model   = YOLO("runs/detect/nuts-counting/weights/best.pt")
metrics = model.val(device="cpu")

print(metrics.box.map50)   # mAP pada IoU = 0.5
print(metrics.box.map)     # mAP pada IoU = 0.5–0.95
print(metrics.box.mp)      # Precision
print(metrics.box.mr)      # Recall
```

**Penjelasan metrik:**
- **mAP50** — mean Average Precision pada IoU ≥ 0.5. Semakin mendekati 1.0, semakin baik
- **mAP50-95** — rata-rata mAP di berbagai threshold IoU (lebih ketat dari mAP50)
- **Precision** — dari semua deteksi yang dibuat model, berapa persen yang benar? = TP / (TP + FP)
- **Recall** — dari semua objek yang ada, berapa persen yang berhasil terdeteksi? = TP / (TP + FN)

**Interpretasi nilai mAP50:**
- ≥ 0.9 → Sangat baik
- ≥ 0.8 → Baik, siap digunakan
- ≥ 0.7 → Cukup, pertimbangkan tambah epoch atau augmentasi data
- < 0.7 → Kurang, perlu training ulang dengan parameter lebih baik

**Confusion Matrix** menampilkan distribusi prediksi benar dan salah:
- **True Positive (TP)**: Objek ada, model mendeteksi dengan benar
- **False Positive (FP)**: Model mendeteksi objek, padahal tidak ada
- **False Negative (FN)**: Objek ada, tapi model tidak mendeteksinya

---

### Cell 25–26: Testing Deteksi Objek

Menjalankan model pada video untuk melihat hasil deteksi secara visual tanpa tracking ID maupun penghitungan. Hasil video tersimpan otomatis di `runs/detect/predict/`.

```python
model.predict(
    source  = VIDEO_PATH,
    conf    = 0.5,    # Confidence minimum 50%
    show    = True,   # Tampil real-time
    save    = True,   # Simpan hasil video
    stream  = True,   # Proses frame per frame (hemat RAM)
    device  = "cpu"
)
```

**Catatan**: Parameter `stream=True` penting untuk video panjang agar tidak menghabiskan RAM — frame diproses satu per satu, bukan dimuat semua sekaligus.

---

### Cell 27–28: Testing Tracking & Counting

Tahap akhir dan utama: menjalankan deteksi lengkap dengan object tracking dan penghitungan otomatis menggunakan `ObjectCounter` dari Ultralytics.

**Cara kerja sistem:**
1. Setiap frame video diproses oleh YOLO untuk mendeteksi objek
2. Algoritma tracking (BotSORT) memberi ID unik pada setiap objek yang terdeteksi
3. Titik tengah setiap objek dipantau setiap frame
4. Ketika titik tengah melewati garis penghitung, ID-nya dicatat ke dalam `set`
5. Objek dengan ID yang sama tidak dihitung dua kali (anti double count)

**Struktur fungsi dalam kode:**
- `buka_video(path)` — membuka file video dan mengembalikan objek capture beserta dimensinya
- `buat_counter(model_path, lebar, tinggi)` — membuat ObjectCounter dengan garis penghitung horizontal di tengah frame
- `gambar_objek(frame, boxes, track_ids, ids_sudah_lewat)` — menggambar bounding box dan titik tengah setiap objek
- `gambar_garis(frame, tinggi, lebar, ada_yang_lewat)` — menggambar garis penghitung (merah/hijau tergantung status)
- `gambar_counted(frame, jumlah)` — menampilkan jumlah counted di pojok kiri atas frame

**Keterangan warna tampilan:**

| Warna | Arti |
|-------|------|
| Biru `(255, 0, 0)` | Objek terdeteksi, belum melewati garis penghitung |
| Hijau `(0, 255, 0)` | Objek sudah melewati garis dan dihitung |
| Garis Merah | Belum ada objek yang melewati garis |
| Garis Hijau | Sudah ada minimal satu objek yang dihitung |

**Detail teknis penting dalam loop utama:**

```python
display = frame.copy()              # Salin frame SEBELUM diproses Ultralytics
hasil   = counter.process(frame)    # Ultralytics memodifikasi frame in-place
ids_sudah_lewat.update(counter.counted_ids)  # Update set ID yang sudah lewat
```

> **Kenapa `frame.copy()` harus sebelum `process()`?**
> Ultralytics memodifikasi frame secara langsung (in-place) saat `counter.process()` dipanggil — termasuk menggambar label ID, confidence score, dan garis ungu miliknya. Dengan menyalin frame lebih dulu, kita punya kanvas bersih untuk menggambar visual sendiri tanpa label bawaan Ultralytics.

---

## 🏗️ Arsitektur Sistem

Berikut adalah alur kerja keseluruhan sistem dari input video hingga output penghitungan:

```
Video Input (MP4)
      ↓
Frame Extraction (cv2.VideoCapture)
      ↓
YOLO Detection (YOLOv8n + best.pt)
      ↓
Object Tracking (BotSORT — ID unik per objek)
      ↓
Line Crossing Detection (titik tengah vs garis)
      ↓
Counting (set ID — anti double count)
      ↓
Visual Output (bounding box + garis + teks counted)
```

---

## 📈 Hyperparameter yang Digunakan

| Parameter | Nilai | Keterangan |
|-----------|-------|------------|
| `epochs` | 100 | Jumlah iterasi pelatihan penuh |
| `imgsz` | 512 | Ukuran gambar input (piksel) |
| `batch` | 16 | Jumlah gambar per batch |
| `patience` | 10 | Early stopping setelah N epoch tanpa peningkatan |
| `conf` (deteksi) | 0.5 | Minimum confidence untuk menampilkan deteksi |
| `iou` (tracking) | 0.7 | Threshold IoU untuk BotSORT |
| Optimizer | Auto (AdamW) | Dipilih otomatis oleh Ultralytics |
| Loss Function | CIoU + BCE | Bawaan YOLOv8 untuk detection task |
| `INTERVAL_FRAME` | 10 | Interval ekstraksi frame untuk anotasi |
| Tracker | BotSORT | Algoritma tracking yang digunakan |

---

## 📊 Hasil dan Evaluasi

Setelah training selesai, model dievaluasi menggunakan data validasi. Metrik utama yang dihasilkan:

- **mAP50** — mean Average Precision pada threshold IoU 0.5
- **mAP50-95** — rata-rata mAP di berbagai threshold IoU (metrik lebih ketat)
- **Precision** — rasio deteksi benar dari semua deteksi yang dibuat
- **Recall** — rasio objek yang berhasil terdeteksi dari semua objek yang ada

Grafik hasil training (`results.png`) menampilkan kurva loss, precision, recall, dan mAP per epoch — berguna untuk mendeteksi overfitting (validation loss naik sementara training loss turun) atau underfitting (kedua loss masih tinggi).

---

## 💾 Penyimpanan Model

Model hasil training disimpan otomatis oleh Ultralytics di:

```
runs/detect/nuts-counting/
├── weights/
│   ├── best.pt    # Model dengan performa terbaik (digunakan untuk inferensi)
│   └── last.pt    # Model dari epoch terakhir
├── results.png    # Grafik kurva training
├── confusion_matrix.png
└── args.yaml      # Konfigurasi training yang digunakan
```

`best.pt` adalah file yang digunakan untuk semua tahap inferensi (testing deteksi, tracking, dan counting).

---

## 🙏 Credit dan Acknowledgments

### Dataset

- **Sumber**: [Kaggle — Video Factory Conveyor](https://www.kaggle.com/datasets/piyushdubey490/video-factory-conveyor)
- **Author**: piyushdubey490
- **Anotasi**: Roboflow — dhelas-workspace / nuts-counting

### Library dan Framework

- **Ultralytics YOLOv8**: https://docs.ultralytics.com/
- **OpenCV**: https://opencv.org/
- **Roboflow**: https://roboflow.com/
- **KaggleHub**: https://github.com/Kaggle/kagglehub

---

## 📚 Referensi Tambahan

1. [Ultralytics YOLOv8 Documentation](https://docs.ultralytics.com/)
2. [YOLOv8 Object Counting Guide](https://docs.ultralytics.com/guides/object-counting/)
3. [ByteTrack Paper](https://arxiv.org/abs/2110.06864)
4. [BoT-SORT Tracker](https://github.com/NirAharon/BoT-SORT)

---

*Dokumen ini dibuat dari notebook YOLO.ipynb*
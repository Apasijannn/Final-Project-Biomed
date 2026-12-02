# Segmentasi Video Operasi Laparoskopi Menggunakan Model AI Ringan

Final Project mata kuliah Teknik Biomedik, Kelompok 6.

Proyek ini mengembangkan model segmentasi ringan (**YOLO26n-seg**) untuk video operasi laparoskopi kolesistektomi. Model mengenali **13 kelas** instrumen bedah dan struktur anatomi, lalu dievaluasi dari sisi akurasi, ketahanan, dan efisiensi komputasi.

Paper rujukan: *Real-Time Surgical Instrument Segmentation Analysis Using YOLOv8 With ByteTrack for Laparoscopic Surgery* (Myo dkk., 2024).

## Tim

| Nama | NRP |
|---|---|
| Muhammad Aditya Nugraha | 5054241004 |
| Shabrina Sarayati | 5054241009 |
| Muhammad Dayyan Ghazanfar Latief | 5054241036 |
| Sitti Aminah | 5054241041 |

## Dataset

Dataset **tidak disertakan** di repo ini. Unduh dari sumber aslinya:

- **CholecSeg8k**: 8.080 frame dari 17 video kolesistektomi, dengan mask semantik 13 kelas. Di Kaggle: `newslab/cholecseg8k`.
- **CholecInstanceSeg** (Scientific Data, 2025): anotasi instance instrumen untuk frame yang sama. Dipakai untuk kelas Grasper dan L-hook Electrocautery.

13 kelas: Black Background, Abdominal Wall, Liver, Gastrointestinal Tract, Fat, Grasper, Connective Tissue, Blood, Cystic Duct, L-hook Electrocautery, Gallbladder, Hepatic Vein, Liver Ligament.

## Struktur repo

```
kaggle/      Tahap 1: segmentasi semantik (CholecSeg8k saja)
  01_prep_cholecseg8k.ipynb          cek data, EDA, split per video, konversi ke label YOLO
  02_train_eval_yolo26n_seg.ipynb    training + evaluasi (mAP, IoU/Dice, ketahanan, FPS)

instance/    Tahap 2: instance segmentation 13 kelas (CholecSeg8k + CholecInstanceSeg)
  01_prep_instance_13kelas.ipynb     gabung label, split resmi CholecInstanceSeg
  02_train_eval_instance_13kelas.ipynb  training + evaluasi, ablation ByteTrack
  03_galeri_label_gestur.ipynb       galeri + label gestur grasper–hook (separating/crossing/overlapping)
  04_cek_anotasi_manual.ipynb        PDF perbandingan anotasi semantik vs instance untuk audit manual
  05_validasi_anotasi.ipynb          validasi otomatis semua frame + daftar frame berisiko

tools/       Skrip lokal
  cholecseg8k_to_yolo.py             konversi CholecSeg8k ke format YOLO-seg
  eval_semantic.py                   evaluasi semantik (IoU, Dice, mIoU, FPS, stabilitas)

presentasi/  Slide progres
Proposal FP Biomedik.pdf
```

## Cara menjalankan

Semua notebook dirancang untuk **Kaggle**. Tambahkan dataset dan output notebook sebelumnya lewat **Add Input**.

**Tahap 1 (semantik):**
1. `kaggle/01`: input CholecSeg8k, cukup CPU.
2. `kaggle/02`: input CholecSeg8k + output `kaggle/01`, GPU T4 x1 atau P100, Internet ON.

**Tahap 2 (instance):**
1. `instance/01`: input CholecSeg8k + CholecInstanceSeg.
2. `instance/02`: input CholecSeg8k + output `instance/01`, GPU, Internet ON.
3. `instance/05`: input CholecSeg8k + output `instance/01`, cukup CPU (± 15–30 menit).
4. `instance/04`: input CholecSeg8k + output `instance/01` (+ output `instance/05` untuk daftar audit). Hasilnya PDF audit.
5. `instance/03`: input CholecSeg8k + output `instance/01` dan `instance/02`.

**Skrip lokal:**

```bash
python tools/cholecseg8k_to_yolo.py inspect  <folder_cholecseg8k>
python tools/cholecseg8k_to_yolo.py convert  <folder_cholecseg8k> <folder_output_yolo>
python tools/eval_semantic.py <best.pt> <folder_cholecseg8k> <folder_output_yolo>
```

Kebutuhan: Python 3, `ultralytics`, `opencv-python`, `numpy`.

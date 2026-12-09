# Run training di Modal

`kel6_modal.py` menjalankan notebook `Final Project FIX/02*.ipynb` (4 model, paralel, masing-masing 1 GPU) lalu `06_grafik_paper.ipynb`, tanpa mengubah notebook. Notebook yang sudah dieksekusi (lengkap dengan output) ikut tersimpan.

Jalankan dari folder proyek (`Final Project/`):

```powershell
pip install modal
modal setup                                   # login, sekali saja
modal volume create kel6-data
modal run modal/kel6_modal.py::ambil_data --drive-id 1EKlyfMBnKq9K4LAPH17TgA7wbNB_-M7y   # zip Drive -> volume, sekali saja
modal run modal/kel6_modal.py                 # 02, 02b, 02c, 02d paralel + grafik 06
modal volume get kel6-out / hasil_modal       # unduh hasil ke folder hasil_modal/
```

Opsi:
- Satu model saja: `modal run modal/kel6_modal.py --models 02`
- Ulang grafik saja: `modal run modal/kel6_modal.py --grafik-saja`
- Ganti GPU (default L4): `$env:KEL6_GPU = "A100"` sebelum `modal run`
- Jangan `modal volume put` folder dataset dari Windows: ~60 ribu file kecil bikin `MemoryError` / `WinError 1450`.

Isi volume `kel6-out`: satu folder per notebook (`runs/<model>/weights/best.pt`, `summary.csv`, `semantic_per_class.csv`, `robustness.csv`, `partial_eval.csv`, gambar PNG, dan notebook ber-output), plus `06_grafik_paper/`.

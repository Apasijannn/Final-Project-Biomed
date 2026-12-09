"""Jalankan notebook training Kelompok 6 di Modal (GPU cloud), tanpa mengubah notebook.

Notebook 02/02b/02c/02d sudah membaca path dari env KAGGLE_INPUT dan KAGGLE_WORKING,
jadi di sini notebook dieksekusi apa adanya (nbconvert) dengan env itu diarahkan ke Modal.

Perintah (jalankan dari folder proyek):
  1x  modal volume create kel6-data
  1x  modal run modal/kel6_modal.py::ambil_data --drive-id 1EKlyfMBnKq9K4LAPH17TgA7wbNB_-M7y
      (jangan `modal volume put` folder dataset dari Windows: MemoryError / WinError 1450)
      modal run modal/kel6_modal.py                       # 4 model paralel + grafik
      modal run modal/kel6_modal.py --models 02           # hanya model utama
      modal run modal/kel6_modal.py --grafik-saja         # ulang notebook 06 saja
      modal volume get kel6-out / hasil_modal             # unduh hasil
GPU diganti lewat env sebelum `modal run`, mis. PowerShell:  $env:KEL6_GPU = "A100"
"""
import os
import shutil
import subprocess
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
NB_DIR = HERE.parent / 'Final Project FIX'
GPU = os.environ.get('KEL6_GPU', 'L4')   # L4 murah & cukup untuk model nano; A100/H100 lebih cepat
NOTEBOOK = {
    '02': '02_train_eval_instance_13kelas_FIX.ipynb',
    '02b': '02b_train_eval_pembanding_yolov8n_FIX.ipynb',
    '02c': '02c_train_eval_pembanding_yolo26s_FIX.ipynb',
    '02d': '02d_train_eval_pembanding_yolo11n_FIX.ipynb',
}
GRAFIK = '06_grafik_paper.ipynb'
DATASET = 'Fix_Data_FP_Biomedic'

app = modal.App('kel6-yolo-seg')
data_vol = modal.Volume.from_name('kel6-data', create_if_missing=True)
out_vol = modal.Volume.from_name('kel6-out', create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version='3.11')
    .apt_install('libgl1', 'libglib2.0-0', 'unzip')
    .pip_install('ultralytics==8.4.215', 'lap==0.5.14', 'pandas', 'matplotlib',
                 'nbconvert', 'ipykernel', 'gdown')
    .add_local_dir(NB_DIR, '/nb')   # folder ini hanya berisi notebook (<1 MB)
)


def jalankan_notebook(nama: str, input_dir: Path, kerja: Path, tujuan: Path) -> None:
    """Eksekusi notebook dengan nbconvert; hasil (termasuk notebook berisi output) disalin ke volume
    walaupun notebook gagal di tengah jalan, supaya bobot/CSV yang sudah jadi tidak hilang."""
    kerja.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, 'KAGGLE_INPUT': str(input_dir), 'KAGGLE_WORKING': str(kerja)}
    p = subprocess.run(['jupyter', 'nbconvert', '--to', 'notebook', '--execute',
                        '--ExecutePreprocessor.timeout=-1', '--ExecutePreprocessor.kernel_name=python3',
                        '--output-dir', str(kerja), '--output', nama, f'/nb/{nama}'], env=env)
    shutil.copytree(kerja, tujuan, symlinks=True, dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns('data'))   # folder data = symlink gambar, tidak perlu
    out_vol.commit()
    if p.returncode != 0:
        raise RuntimeError(f'{nama} gagal (lihat {tujuan.name}/{nama} untuk sel yang error)')


@app.function(image=image, gpu=GPU, cpu=8, memory=32768, timeout=10 * 3600,
              volumes={'/data': data_vol, '/out': out_vol})
def train(kunci: str) -> str:
    sumber = Path('/data') / DATASET
    assert (sumber / 'manifest.csv').exists(), f'Dataset belum ada di volume kel6-data:/{DATASET}'
    # salin ke disk lokal container: baca gambar per epoch jauh lebih cepat daripada dari volume jaringan
    lokal = Path('/tmp/input')
    shutil.copytree(sumber, lokal / DATASET)
    nama = NOTEBOOK[kunci]
    jalankan_notebook(nama, lokal, Path('/tmp/kerja'), Path('/out') / Path(nama).stem)
    return nama


@app.function(image=image, cpu=4, memory=8192, timeout=1800, volumes={'/out': out_vol})
def grafik() -> None:
    out_vol.reload()   # ambil hasil training terbaru
    lokal = Path('/tmp/input')
    shutil.copytree('/out', lokal, ignore=shutil.ignore_patterns('06_grafik_paper', 'weights'))
    jalankan_notebook(GRAFIK, lokal, Path('/tmp/kerja'), Path('/out/06_grafik_paper'))


@app.function(image=image, cpu=4, memory=8192, timeout=3 * 3600, volumes={'/data': data_vol})
def ambil_data(drive_id: str) -> None:
    """Alternatif upload: unduh zip dataset dari Google Drive (link 'Anyone with the link') langsung ke volume."""
    import gdown
    z = '/tmp/dataset.zip'
    gdown.download(id=drive_id, output=z, quiet=False)
    subprocess.run(['unzip', '-q', '-o', z, '-d', '/data'], check=True)
    assert (Path('/data') / DATASET / 'manifest.csv').exists(), 'isi zip tidak berbentuk Fix_Data_FP_Biomedic/...'
    data_vol.commit()


@app.local_entrypoint()
def main(models: str = '02,02b,02c,02d', grafik_saja: bool = False):
    if not grafik_saja:
        kunci = [k.strip() for k in models.split(',') if k.strip()]
        salah = set(kunci) - set(NOTEBOOK)
        assert not salah, f'model tidak dikenal: {salah}; pilihan: {list(NOTEBOOK)}'
        print(f'Training {kunci} paralel di GPU {GPU}...')
        for k, r in zip(kunci, train.map(kunci, return_exceptions=True)):
            print(f'  {k}:', 'GAGAL ' + str(r) if isinstance(r, Exception) else 'selesai')
    print('Membuat grafik paper (notebook 06)...')
    grafik.remote()
    print('Selesai. Unduh hasil: modal volume get kel6-out / hasil_modal')

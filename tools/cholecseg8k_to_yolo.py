"""CholecSeg8k -> format YOLO-seg (13 kelas), split per VIDEO (anti data leakage).

Pakai:
  1) Cek nilai piksel watershed mask dulu (WAJIB sekali di awal):
       python cholecseg8k_to_yolo.py inspect  D:/data/cholecseg8k
  2) Konversi + split:
       python cholecseg8k_to_yolo.py convert  D:/data/cholecseg8k  D:/data/cholecseg8k_yolo
  3) Self-check skrip (tanpa dataset):
       python cholecseg8k_to_yolo.py selftest

Struktur dataset asumsi (versi Kaggle newslab/cholecseg8k):
  <root>/video01/video01_00080/frame_80_endo.png
  <root>/video01/video01_00080/frame_80_endo_watershed_mask.png
"""
import json
import random
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

# Urutan kelas = Tabel I paper CholecSeg8k (ID 0..12).
CLASSES = [
    "Black Background", "Abdominal Wall", "Liver", "Gastrointestinal Tract", "Fat",
    "Grasper", "Connective Tissue", "Blood", "Cystic Duct", "L-hook Electrocautery",
    "Gallbladder", "Hepatic Vein", "Liver Ligament",
]
# Nilai piksel watershed mask -> ID kelas. Nilai ini dari notebook komunitas,
# BUKAN dari paper. Cocokkan dengan hasil `inspect` sebelum convert.
# Nilai yang tidak ada di sini akan bikin skrip berhenti (fail loud, bukan diam-diam salah).
WATERSHED_TO_CLASS = {
    50: 0, 11: 1, 21: 2, 13: 3, 12: 4, 31: 5, 23: 6,
    24: 7, 25: 8, 32: 9, 22: 10, 33: 11, 5: 12,
}
MIN_AREA_PX = 50   # potongan region lebih kecil dari ini dibuang (noise anotasi)
SPLIT = (0.70, 0.15, 0.15)  # proporsi VIDEO, bukan frame
SEED = 42


def frames(root):
    for img in sorted(Path(root).glob("video*/video*_*/*_endo.png")):
        yield img, img.with_name(img.stem + "_watershed_mask.png")


def read_mask(path):
    m = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if m is None:
        raise FileNotFoundError(path)
    return m if m.ndim == 2 else m[..., 0]  # 3 channel bernilai sama


def mask_to_yolo_lines(mask):
    """Mask semantik -> baris YOLO-seg. Tiap region terhubung = 1 instance."""
    unknown = set(np.unique(mask).tolist()) - WATERSHED_TO_CLASS.keys()
    if unknown:
        raise ValueError(f"Nilai mask tak dikenal {sorted(unknown)}; cek dengan `inspect`.")
    h, w = mask.shape
    lines = []
    for value, cls in WATERSHED_TO_CLASS.items():
        binary = (mask == value).astype(np.uint8)
        if not binary.any():
            continue
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            if cv2.contourArea(c) < MIN_AREA_PX or len(c) < 3:
                continue
            pts = c.reshape(-1, 2).astype(float) / [w, h]
            lines.append(f"{cls} " + " ".join(f"{v:.6f}" for v in pts.flatten()))
    return lines


def split_videos(videos):
    vids = sorted(videos)
    random.Random(SEED).shuffle(vids)
    n_tr = round(len(vids) * SPLIT[0])
    n_va = max(1, (len(vids) - n_tr) // 2)  # sisa dibagi; test >= val
    return {"train": vids[:n_tr], "val": vids[n_tr:n_tr + n_va], "test": vids[n_tr + n_va:]}


def inspect(root, limit=500):
    counts, n = Counter(), 0
    for _, m in frames(root):
        if not m.exists():
            continue
        vals, cnt = np.unique(read_mask(m), return_counts=True)
        counts.update(dict(zip(vals.tolist(), cnt.tolist())))
        n += 1
        if n >= limit:
            break
    total = sum(counts.values())
    print(f"{n} mask dicek. Nilai piksel -> kelas (versi skrip) -> % piksel:")
    for v, c in sorted(counts.items()):
        name = CLASSES[WATERSHED_TO_CLASS[v]] if v in WATERSHED_TO_CLASS else "!! TIDAK DIKENAL"
        print(f"  {v:>4} -> {name:<24} {100 * c / total:6.2f}%")


def convert(root, out):
    out = Path(out)
    items = list(frames(root))
    if not items:
        sys.exit(f"Tidak ada *_endo.png di {root}. Cek struktur folder.")
    split = split_videos({img.parts[-3] for img, _ in items})
    video_split = {v: s for s, vs in split.items() for v in vs}
    stats = {s: Counter() for s in split}
    for img, m in items:
        s = video_split[img.parts[-3]]
        name = f"{img.parent.name}_{img.stem}"
        (out / "images" / s).mkdir(parents=True, exist_ok=True)
        (out / "labels" / s).mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out / "images" / s / f"{name}.png"), cv2.imread(str(img)))
        lines = mask_to_yolo_lines(read_mask(m))
        (out / "labels" / s / f"{name}.txt").write_text("\n".join(lines))
        stats[s].update(int(l.split()[0]) for l in lines)
    (out / "split.json").write_text(json.dumps(split, indent=2))
    (out / "data.yaml").write_text(
        f"path: {out.resolve().as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\n"
        + "names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(CLASSES))
    )
    for s, vs in split.items():
        print(f"{s}: {len(vs)} video {vs}")
        print("   instance/kelas:", {CLASSES[k]: v for k, v in sorted(stats[s].items())})


def selftest():
    mask = np.full((48, 64), 50, np.uint8)       # background
    mask[5:20, 5:25] = 31                         # grasper instance 1
    mask[30:45, 40:60] = 31                       # grasper instance 2 (terpisah)
    mask[25:40, 5:20] = 21                        # liver
    mask[0, 63] = 21                              # noise 1 piksel -> dibuang
    lines = mask_to_yolo_lines(mask)
    cls = Counter(int(l.split()[0]) for l in lines)
    assert cls[5] == 2, cls                       # 2 grasper terpisah = 2 instance
    assert cls[2] == 1, cls                       # noise liver tidak ikut
    assert all(0 <= float(v) <= 1 for l in lines for v in l.split()[1:])
    try:
        mask_to_yolo_lines(np.full((4, 4), 99, np.uint8))
        raise AssertionError("nilai tak dikenal harus error")
    except ValueError:
        pass
    s = split_videos([f"video{i:02d}" for i in range(17)])
    assert not set(s["train"]) & set(s["test"]) and sum(map(len, s.values())) == 17
    print("selftest OK:", {k: len(v) for k, v in s.items()}, "video per split")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "selftest"
    {"inspect": lambda: inspect(sys.argv[2]),
     "convert": lambda: convert(sys.argv[2], sys.argv[3]),
     "selftest": selftest}[cmd]()

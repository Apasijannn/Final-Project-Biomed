"""Evaluasi YOLO26n-seg sebagai segmentasi SEMANTIK: IoU & Dice per kelas, mIoU, FPS,
dan stabilitas antar-frame. Opsi --track = ablation dengan ByteTrack bawaan Ultralytics.

  python eval_semantic.py runs/segment/train/weights/best.pt  D:/data/cholecseg8k  D:/data/cholecseg8k_yolo
  python eval_semantic.py best.pt D:/data/cholecseg8k D:/data/cholecseg8k_yolo --track
  python eval_semantic.py selftest

Ground truth diambil dari watershed mask ASLI (bukan polygon hasil konversi),
jadi error konversi tidak ikut menguntungkan model.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from cholecseg8k_to_yolo import CLASSES, WATERSHED_TO_CLASS, read_mask

N = len(CLASSES)
LUT = np.zeros(256, np.uint8)
for v, c in WATERSHED_TO_CLASS.items():
    LUT[v] = c


def result_to_semantic(r, shape):
    """Isi polygon prediksi ke peta kelas; confidence tinggi menimpa yang rendah."""
    sem = np.zeros(shape, np.uint8)  # piksel tanpa prediksi -> kelas 0
    if r.masks is None:
        return sem
    order = np.argsort(r.boxes.conf.cpu().numpy())
    cls = r.boxes.cls.cpu().numpy().astype(int)
    for i in order:
        poly = r.masks.xy[i]
        if len(poly) >= 3:
            cv2.fillPoly(sem, [poly.astype(np.int32)], int(cls[i]))
    return sem


def confusion(gt, pred):
    return np.bincount(gt.ravel().astype(int) * N + pred.ravel(), minlength=N * N).reshape(N, N)


def scores(cm):
    tp = np.diag(cm).astype(float)
    fp, fn = cm.sum(0) - tp, cm.sum(1) - tp
    present = cm.sum(1) > 0  # kelas yang ada di GT test
    with np.errstate(divide="ignore", invalid="ignore"):
        iou, dice = tp / (tp + fp + fn), 2 * tp / (2 * tp + fp + fn)
    return iou, dice, present


def evaluate(weights, raw_root, yolo_root, track=False):
    from ultralytics import YOLO
    model = YOLO(weights)
    test_videos = json.loads((Path(yolo_root) / "split.json").read_text())["test"]
    cm, ms, stab = np.zeros((N, N), np.int64), [], []
    for video in test_videos:
        for clip in sorted((Path(raw_root) / video).glob(f"{video}_*")):
            imgs = sorted(clip.glob("*_endo.png"), key=lambda p: int(p.stem.split("_")[1]))
            # track: satu panggilan per klip -> tracker di-reset tiap klip, urutan frame terjaga
            run = model.track(imgs, persist=False, stream=True, verbose=False, conf=0.1,
                              tracker="bytetrack.yaml") if track else \
                model.predict(imgs, stream=True, verbose=False, conf=0.25)
            prev = None
            for img, r in zip(imgs, run):
                gt = LUT[read_mask(img.with_name(img.stem + "_watershed_mask.png"))]
                pred = result_to_semantic(r, gt.shape)
                cm += confusion(gt, pred)
                ms.append(sum(r.speed.values()))
                if prev is not None:  # stabilitas: mIoU prediksi frame t vs t+1
                    i, _, p = scores(confusion(prev, pred))
                    stab.append(np.nanmean(i[p]))
                prev = pred
    iou, dice, present = scores(cm)
    print(f"{'Kelas':<24}{'IoU':>8}{'Dice':>8}")
    for k in range(N):
        print(f"{CLASSES[k]:<24}{iou[k]:8.3f}{dice[k]:8.3f}" + ("" if present[k] else "  (tidak ada di test)"))
    print(f"mIoU {np.nanmean(iou[present]):.3f} | mDice {np.nanmean(dice[present]):.3f}")
    print(f"Latensi rata2 {np.mean(ms):.1f} ms/frame (pre+infer+post) = {1000 / np.mean(ms):.1f} FPS")
    print(f"Stabilitas antar-frame (mIoU t vs t+1): {np.mean(stab):.3f}  track={track}")


def selftest():
    gt = np.array([[0, 0, 5, 5], [2, 2, 5, 5]])
    pred = np.array([[0, 0, 5, 0], [2, 2, 5, 5]])
    iou, dice, present = scores(confusion(gt, pred))
    assert abs(iou[5] - 0.75) < 1e-9 and abs(iou[0] - 2 / 3) < 1e-9 and iou[2] == 1
    assert present.sum() == 3 and abs(dice[5] - 6 / 7) < 1e-9
    print("selftest OK")


if __name__ == "__main__":
    if sys.argv[1] == "selftest":
        selftest()
    else:
        evaluate(sys.argv[1], sys.argv[2], sys.argv[3], track="--track" in sys.argv)

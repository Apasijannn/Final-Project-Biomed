"""Demo presentasi: segmentasi instance video laparoskopi (13 kelas, YOLO-seg).

Jalankan dari folder project:   python demo/app.py     lalu buka http://127.0.0.1:7860
Spesifikasi tampilan: design/design.md

Semua isi folder di bawah opsional. Tanpa itu app jalan dalam MODE SIMULASI
(frame sintetis + prediksi tiruan) supaya tampilan bisa dicoba sebelum training selesai.
  demo/models/<Nama Model>/best.pt          bobot dari notebook 02 / 02b / 02c / 02d
  demo/models/<Nama Model>/best.engine      TensorRT FP16 opsional (640x640, batch 1)
                                            nama folder: YOLO26n-seg, YOLOv8n-seg, YOLO11n-seg, YOLO26s-seg
  demo/models/<Nama Model>/summary.csv      (opsional) angka test set untuk tab Perbandingan Model
  demo/models/<Nama Model>/robustness.csv   (opsional) grafik mIoU vs gangguan
  demo/samples/frames/<nama>.png            frame test
  demo/samples/gt/<nama>.png                mask semantik GT (nilai 0-12, 255 = diabaikan)
  demo/samples/clips/<klip>/*.png           urutan frame untuk tab Video (nama klip mis. video20_klip3)
"""
import base64, logging, os, re, time, zlib
from pathlib import Path
from threading import Lock
from urllib.parse import quote

import cv2
import numpy as np
import pandas as pd
import gradio as gr

HERE = Path(__file__).parent
MODELS_DIR, SAMPLES_DIR, TMP = HERE / 'models', HERE / 'samples', HERE / '.cache'
TMP.mkdir(exist_ok=True)

CLASSES = ['Black Background', 'Abdominal Wall', 'Liver', 'GI Tract', 'Fat', 'Grasper', 'Connective Tissue',
           'Blood', 'Cystic Duct', 'L-hook', 'Gallbladder', 'Hepatic Vein', 'Liver Ligament']
HEX = ['#636e72', '#e84393', '#8e44ad', '#c0392b', '#f39c12', '#f1c40f', '#a3cb38',
       '#ff4d4d', '#16a085', '#00b4d8', '#2ecc71', '#3742fa', '#fd79a8']
RGB = [tuple(int(h[i:i + 2], 16) for i in (1, 3, 5)) for h in HEX]
N, INSTR, MIN_AREA = len(CLASSES), {5: 'GRASPER', 9: 'L-HOOK'}, 300
KINDS = ['Bersih', 'Blur', 'Gelap', 'Terang', 'Noise']
MAIN, ORDER = 'YOLO26n-seg', ['YOLO26n-seg', 'YOLOv8n-seg', 'YOLO11n-seg', 'YOLO26s-seg']
# Hasil test baseline YOLO26n-seg (notebook 02 lama). Hanya berlaku untuk YOLO26n-seg.
BASELINE_ROBUST = {'Bersih': 0.653, 'Blur': 0.608, 'Gelap': 0.659, 'Terang': 0.603, 'Noise': 0.401}
BASELINE_SUMMARY = {'mAP50': 0.647, 'mAP50-95': 0.449, 'mIoU': 0.649, 'FPS': 10.75}
ROBUST_KEY = {'bersih': 'Bersih', 'motion_blur_9': 'Blur', 'gelap_0.6': 'Gelap', 'terang_1.4': 'Terang', 'noise_15': 'Noise'}
SIM = 'simulasi'
DASH = '—'


# ---------- data ----------
def synthetic(seed, shift=0):
    """Frame laparoskopi tiruan + GT-nya, hanya untuk mode simulasi."""
    rng = np.random.default_rng(seed)
    h, w = 480, 854
    gt = np.full((h, w), 4, np.uint8)                                          # fat
    cv2.ellipse(gt, (180 + 20 * seed, 130), (330, 190), 10, 0, 360, 2, -1)      # liver
    cv2.ellipse(gt, (520, 230 + 10 * seed), (110, 170), -35, 0, 360, 10, -1)    # gallbladder
    cv2.rectangle(gt, (0, 0), (w, 18), 0, -1); cv2.rectangle(gt, (0, h - 18), (w, h), 0, -1)
    cv2.line(gt, (-40 + shift, 470), (300 + shift, 330), 5, 46)                 # grasper
    cv2.line(gt, (300 + shift, 330), (390 + shift, 300), 5, 22)
    cv2.line(gt, (900 - shift, 500), (690 - shift, 330), 9, 30)                 # l-hook
    cv2.ellipse(gt, (675 - shift, 318), (18, 22), 0, 180, 360, 9, 7)
    base = {0: (20, 14, 14), 2: (120, 40, 60), 4: (225, 170, 70), 5: (150, 150, 150), 9: (60, 60, 65), 10: (190, 160, 150)}
    img = np.zeros((h, w, 3), np.float32)
    for k, c in base.items():
        img[gt == k] = c
    img += rng.normal(0, 10, img.shape) + cv2.resize(rng.normal(0, 25, (12, 20, 1)), (w, h))[..., None]
    img = cv2.GaussianBlur(np.clip(img, 0, 255).astype(np.uint8), (0, 0), 2.5)
    return img, gt


def read_rgb(path):
    img = cv2.imread(str(path))
    return None if img is None else cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def load_samples():
    frames = sorted((SAMPLES_DIR / 'frames').glob('*.png'))
    if frames:
        out = []
        for f in frames:
            g = SAMPLES_DIR / 'gt' / f.name
            out.append({'id': f.stem, 'img': read_rgb(f),
                        'gt': cv2.imread(str(g), cv2.IMREAD_UNCHANGED) if g.exists() else None})
        return out
    return [dict(zip(('img', 'gt'), synthetic(i)), id=f'sintetis_{i}') for i in range(3)]


def load_clips():
    """{label: {'frames': [path] | None, 'seed': int}}. Tanpa klip asli dibuat 3 klip sintetis (80 frame)."""
    clips = {}
    for d in sorted((SAMPLES_DIR / 'clips').glob('*')):
        fs = sorted(d.glob('*.png'))
        if d.is_dir() and fs:
            clips[f'{d.name.replace("_", " · ")} · {len(fs)} frame'] = {'frames': fs, 'seed': None, 'fps': 25}
    return clips or {f'sintetis · klip {i + 1} · 80 frame': {'frames': None, 'seed': i, 'fps': 25} for i in range(3)}


def clip_frames(clip):
    """-> (daftar frame RGB, daftar GT atau None, fps sumber)."""
    if clip['frames']:
        return [read_rgb(p) for p in clip['frames']], [None] * len(clip['frames']), clip['fps']
    pairs = [synthetic(clip['seed'], shift=int(60 * np.sin(i / 9 + clip['seed']))) for i in range(80)]
    return [p[0] for p in pairs], [p[1] for p in pairs], clip['fps']


def canonical(name):
    key = re.sub(r'[^a-z0-9]', '', name.lower())
    return next((m for m in ORDER if re.sub(r'[^a-z0-9]', '', m.lower()) == key), name)


def find_models():
    found = {canonical(d.name): d for d in sorted(MODELS_DIR.glob('*'))
             if any(p.is_file() for p in model_files(d))}
    return dict(sorted(found.items(), key=lambda kv: ORDER.index(kv[0]) if kv[0] in ORDER else 99)) or {SIM: None}


def model_files(folder):
    if os.getenv('LAPARO_BACKEND') == 'pytorch':
        return [folder / 'best.pt']
    return [folder / 'best.engine', folder / 'best.pt']


SAMPLES, CLIPS, MODELS = load_samples(), load_clips(), find_models()
SIM_MODE = SIM in MODELS
_yolo, _pred_cache = {}, {}
_inference_lock = Lock()  # Gradio callbacks can share the same TensorRT context and output buffers.


def model_label(m):
    if m == SIM:
        return 'Simulasi (belum ada bobot)'
    preferred = model_files(MODELS[m])[0]
    suffix = ' · TensorRT FP16' if preferred.suffix == '.engine' and preferred.is_file() else ''
    return (f'{m} (utama)' if m == MAIN else m) + suffix


def active_backend(m):
    return _yolo[m][2] if m in _yolo else 'Simulasi' if m == SIM else DASH


def model_csv(name, file):
    p = MODELS.get(name) and MODELS[name] / file
    return pd.read_csv(p) if p and p.exists() else None


# ---------- inferensi ----------
def perturb(img, kind, t, seed=0):
    """Sama dengan uji ketahanan di notebook 02 pada t = 0.5 (blur 15, gelap 0.6, terang 1.4, noise 15)."""
    if kind == 'Blur':
        k = 3 + 2 * round(12 * t); ker = np.zeros((k, k), np.float32); ker[k // 2, :] = 1 / k
        return cv2.filter2D(img, -1, ker)
    if kind == 'Gelap':  return cv2.convertScaleAbs(img, alpha=1 - 0.8 * t)
    if kind == 'Terang': return cv2.convertScaleAbs(img, alpha=1 + 0.8 * t)
    if kind == 'Noise':
        return np.clip(img + np.random.default_rng(seed).normal(0, 30 * t, img.shape), 0, 255).astype(np.uint8)
    return img


def result_to_semantic(r, shape):
    """Sama dengan evaluator notebook 02 FIX: mask raster, confidence tinggi menimpa yang rendah, kosong = kelas 0."""
    if r.masks is None or len(r.boxes) == 0:
        return np.zeros(shape, np.uint8), 0
    masks = r.masks.data
    if masks.is_cuda and masks.shape[-2:] == tuple(shape):
        import torch

        # Rank in confidence order so the maximum selects the same class as CPU overwrites.
        ids = r.boxes.cls.to(torch.int32)
        order = torch.argsort(r.boxes.conf, stable=True)
        rank = torch.argsort(order).to(torch.int32) + 1
        packed = (rank * 16 + ids).view(-1, 1, 1)
        sem = (((masks > 0.5) * packed).amax(dim=0) & 15).to(torch.uint8)
        return sem.cpu().numpy(), len(r.boxes)
    sem = np.zeros(shape, np.uint8)
    cls = r.boxes.cls.cpu().numpy().astype(int)
    data = r.masks.data.cpu().numpy() > 0.5
    keep = [i for i in np.argsort(r.boxes.conf.cpu().numpy(), kind='stable') if 0 <= cls[i] < N]
    for i in keep:
        m = data[i]
        if m.shape != tuple(shape):
            m = cv2.resize(m.astype(np.uint8), (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST).astype(bool)
        sem[m] = cls[i]
    return sem, len(keep)


def load_predictor(model):
    from ultralytics import YOLO

    options = dict(imgsz=640, rect=False, batch=1, verbose=False, retina_masks=True)
    failure = None
    for path in model_files(MODELS[model]):
        if not path.is_file():
            continue
        engine = path.suffix == '.engine'
        kwargs = {**options, **({'device': 0} if engine else {})}
        try:
            if engine:
                import torch
                import tensorrt  # Fail here, without an implicit package installation by Ultralytics.
                if not torch.cuda.is_available():
                    raise RuntimeError('CUDA tidak tersedia')
            yolo = YOLO(str(path), task='segment')
            if len(yolo.names) != N:
                raise ValueError(f'Model harus memiliki {N} kelas')
            yolo.predict(np.zeros((480, 854, 3), np.uint8), conf=.25, **kwargs)
            return yolo, kwargs, 'TensorRT FP16' if engine else 'PyTorch'
        except Exception as exc:
            failure = exc
            logging.getLogger(__name__).warning('Gagal memuat %s: %s', path, exc)
    raise gr.Error(f'Bobot {model} gagal dimuat. Periksa folder model dan log terminal.',
                   title='Model gagal dimuat') from failure


def simulate(gt, seed, severity):
    """Prediksi tiruan: GT yang digeser, dikikis atau ditebalkan. Makin berat gangguan, makin rusak."""
    rng = np.random.default_rng(seed)
    pred = np.zeros_like(gt)
    for k in np.unique(gt):
        if k in (0, 255):
            continue
        m = (gt == k).astype(np.uint8)
        if rng.random() < 0.6 * severity and k not in INSTR:
            continue  # kelas terlewat
        s = int(5 + 30 * severity * rng.random())
        m = (cv2.erode if rng.random() < 0.5 else cv2.dilate)(m, np.ones((s, s), np.uint8))
        m = np.roll(m, int(rng.integers(-8, 9)), axis=1)
        pred[(m > 0) & (pred == 0)] = k
    return pred


def components(sem, classes):
    out = []
    for k in classes:
        n, _, st, cen = cv2.connectedComponentsWithStats((sem == k).astype(np.uint8))
        out += [(k, cen[i]) for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= MIN_AREA]
    return out


def predict(sample, model, kind, t, conf, cache=True):
    """-> (input yang diberi gangguan, peta kelas prediksi, ms atau None, jumlah instance). None kalau bobot tidak ada."""
    if model not in MODELS:
        return None
    key = (sample['id'], model, kind, round(t, 2), round(conf, 2))
    if cache and key in _pred_cache:
        return _pred_cache[key]
    img = perturb(sample['img'], kind, t if kind != 'Bersih' else 0, zlib.crc32(sample['id'].encode()))
    if MODELS[model] is None:
        sev = 0.1 + {'Bersih': 0, 'Blur': 0.4, 'Gelap': 0.1, 'Terang': 0.4, 'Noise': 1.2}[kind] * t
        gt = sample['gt'] if sample['gt'] is not None else np.zeros(img.shape[:2], np.uint8)
        sem = simulate(gt, zlib.crc32(sample['id'].encode()) + KINDS.index(kind), sev)
        ms, n_inst = None, len(components(sem, range(1, N)))
    else:
        with _inference_lock:
            if model not in _yolo:
                _yolo[model] = load_predictor(model)
            yolo, kwargs, _ = _yolo[model]
            t0 = time.perf_counter()
            r = yolo.predict(cv2.cvtColor(img, cv2.COLOR_RGB2BGR), conf=conf, **kwargs)[0]
            sem, n_inst = result_to_semantic(r, img.shape[:2])
            ms = (time.perf_counter() - t0) * 1000
    res = (img, sem, ms, n_inst)
    if cache:
        _pred_cache[key] = res
    return res


def frame_iou(gt, pred):
    keep = gt != 255
    cm = np.bincount(gt[keep].astype(int) * N + pred[keep], minlength=N * N).reshape(N, N)
    tp = np.diag(cm).astype(float)
    with np.errstate(divide='ignore', invalid='ignore'):
        iou = tp / (cm.sum(0) + cm.sum(1) - tp)
    return iou, cm.sum(1) > 0


def frame_miou(gt, sem):
    if gt is None:
        return None
    iou, present = frame_iou(gt, sem)
    return float(np.nanmean(iou[present]))


# ---------- gambar ----------
def overlay(img, sem, classes, alpha=0.45):
    out = img.astype(np.float32)
    for k in classes:
        m = sem == k
        if k and m.any():
            out[m] = out[m] * (1 - alpha) + np.array(RGB[k]) * alpha
    out = out.astype(np.uint8)
    for k in classes:
        if k:
            cs, _ = cv2.findContours((sem == k).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(out, cs, -1, RGB[k], 2, cv2.LINE_AA)
    return tags(out, sem, classes)


def tags(img, sem, classes):
    """Label kecil 'GRASPER 1' dengan garis penunjuk untuk tiap instance instrumen."""
    count, sc = {}, img.shape[1] / 854
    for k, (cx, cy) in components(sem, [c for c in INSTR if c in classes]):
        count[k] = count.get(k, 0) + 1
        text = f'{INSTR[k]} {count[k]}'
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, 0.5 * sc, 1)
        p = (int(cx), int(cy))
        x = int(np.clip(cx - tw / 2, 6, img.shape[1] - tw - 16)); y = int(np.clip(cy - 70 * sc, th + 12, img.shape[0]))
        cv2.line(img, p, (x + tw // 2, y + 6), (255, 255, 255), 1, cv2.LINE_AA)
        cv2.circle(img, p, int(4 * sc), (255, 255, 255), -1, cv2.LINE_AA)
        cv2.rectangle(img, (x - 8, y - th - 8), (x + tw + 8, y + 6), (31, 45, 61), -1)
        cv2.rectangle(img, (x - 8, y - th - 8), (x + tw + 8, y + 6), (230, 236, 240), 1)
        cv2.putText(img, text, (x, y - 1), cv2.FONT_HERSHEY_DUPLEX, 0.5 * sc, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def error_view(img, gt, pred):
    out = img.astype(np.float32) * 0.6
    valid = gt != 255
    for m, c, a in (((pred == gt) & valid, (46, 204, 113), 0.3),
                    ((pred != gt) & (pred != 0) & valid, (231, 76, 60), 0.75),
                    ((pred == 0) & (gt != 0) & valid, (52, 120, 246), 0.75)):
        out[m] = out[m] * (1 - a) + np.array(c) * a
    return out.astype(np.uint8)


def empty_panel(shape, text):
    """Panel kosong seukuran frame, supaya tiga/enam slot tetap sejajar."""
    h, w = shape[:2]
    img = np.full((h, w, 3), (244, 249, 249), np.uint8)
    sc = w / 854
    m = int(14 * sc)
    for x in range(m, w - m, int(18 * sc)):   # bingkai putus-putus tipis
        for y in (m, h - m):
            cv2.line(img, (x, y), (min(x + int(9 * sc), w - m), y), (199, 222, 224), max(1, int(2 * sc)))
    for y in range(m, h - m, int(18 * sc)):
        for x in (m, w - m):
            cv2.line(img, (x, y), (x, min(y + int(9 * sc), h - m)), (199, 222, 224), max(1, int(2 * sc)))
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, 0.8 * sc, 1)
    cv2.putText(img, text, ((w - tw) // 2, (h + th) // 2), cv2.FONT_HERSHEY_DUPLEX, 0.8 * sc, (107, 124, 143), 1, cv2.LINE_AA)
    return img


# ---------- potongan HTML ----------
def header_html():
    if SIM_MODE:
        status = '<span class="pill warn"><i></i>Mode simulasi · bobot belum tersedia</span>'
    else:
        status = f'<span class="pill ok"><i></i>{len(MODELS)} model siap</span>'
    return ('<header class="hdr"><div><div class="eyebrow">Proyek Akhir</div>'
            '<h1>Segmentasi Instance Video Laparoskopi</h1>'
            '<p>YOLO26n-seg · Kelompok 6</p></div>'
            f'<div class="hdr-meta"><span class="pill">{N} kelas</span>'
            '<span class="pill">Kolesistektomi laparoskopik</span>' + status + '</div></header>')


def title(t, cls=''): return f'<div class="vtitle {cls}">{t}</div>'


def sim_note():
    if not SIM_MODE:
        return ''
    return ('<div class="callout" role="status"><b>Bobot model belum tersedia</b>'
            '<span>Hasil yang tampil adalah prediksi simulasi. Letakkan <code>best.pt</code> di folder '
            '<code>demo/models/&lt;Model&gt;/</code> lalu jalankan ulang app.</span></div>')


def legend_html(classes):
    if not classes:
        return '<div class="legend"></div>'
    return '<div class="legend">' + ''.join(
        f'<span><i style="background:{HEX[k]}"></i>{CLASSES[k]}</span>' for k in classes) + '</div>'


def fmt(v, spec):
    return DASH if v is None or (isinstance(v, float) and np.isnan(v)) else format(v, spec)


def metrics_html(ms, miou, n_inst, model):
    rows = [('FRAME → MASK', DASH if ms is None else f'{ms:.0f} ms'), ('MIOU', fmt(miou, '.2f')),
            ('INSTANCE', str(n_inst)), ('BACKEND', active_backend(model))]
    return '<div class="metrics">' + ''.join(f'<span class="ml">{a}</span><span class="mv">{b}</span>' for a, b in rows) + '</div>'


def bars_html(gt, sem):
    head = '<div class="sec">IOU PER KELAS</div>'
    if gt is None:
        return head + '<p class="note">Ground truth tidak tersedia untuk gambar ini.</p>'
    iou, present = frame_iou(gt, sem)
    top = sorted((k for k in range(1, N) if present[k] and not np.isnan(iou[k])), key=lambda k: -iou[k])[:5]
    return head + '<div class="bars">' + ''.join(
        f'<div class="bar"><span class="bn">{CLASSES[k]}</span><span class="bt"><i style="width:{iou[k] * 100:.0f}%;'
        f'background:{HEX[k]}"></i></span><span class="bv">{iou[k]:.2f}</span></div>' for k in top) + '</div>'


def robust_values(model):
    df = model_csv(model, 'robustness.csv')
    if df is not None and {'kondisi', 'mIoU'} <= set(df.columns):
        vals = {ROBUST_KEY[r.kondisi]: r.mIoU for r in df.itertuples() if r.kondisi in ROBUST_KEY}
        if len(vals) == len(KINDS):
            return vals, 'test set'
    if model in (MAIN, SIM):
        return BASELINE_ROBUST, 'baseline'
    return None, ''


def chart_html(model, kind):
    head = '<div class="sec">MIOU VS GANGGUAN'
    vals, src = robust_values(model)
    if vals is None:
        return head + '</div><p class="note">Belum ada robustness.csv untuk model ini.</p>'
    w, h, l, r, tp, bt = 360, 150, 34, 12, 10, 24
    lo = min(0.3, np.floor(min(vals.values()) * 10) / 10); hi = max(0.7, np.ceil(max(vals.values()) * 10) / 10)
    xs = [l + i * (w - l - r) / (len(KINDS) - 1) for i in range(len(KINDS))]
    y = lambda v: tp + (hi - v) / (hi - lo) * (h - tp - bt)
    grid = ''.join(f'<line x1="{l}" x2="{w - r}" y1="{y(v):.1f}" y2="{y(v):.1f}" class="g"/>'
                   f'<text x="{l - 6}" y="{y(v) + 4:.1f}" class="ax" text-anchor="end">{v:.1f}</text>'
                   for v in np.arange(lo, hi + 0.01, 0.1))
    pts = ' '.join(f'{x:.1f},{y(vals[k]):.1f}' for x, k in zip(xs, KINDS))
    dots = ''.join(f'<circle cx="{x:.1f}" cy="{y(vals[k]):.1f}" r="{5.5 if k == kind else 3.5}" '
                   f'class="{"cur" if k == kind else "pt"}"/>'
                   f'<text x="{x:.1f}" y="{h - 6}" class="ax" text-anchor="middle">{k}</text>' for x, k in zip(xs, KINDS))
    table = ''.join(f'<span>{vals[k]:.3f}</span>' for k in KINDS)
    return (f'{head} <span class="src">{src}</span></div>'
            f'<svg viewBox="0 0 {w} {h}" class="chart" role="img" aria-label="mIoU per kondisi gangguan">'
            f'{grid}<polyline points="{pts}" class="ln"/>{dots}</svg>'
            f'<div class="vals" style="margin-left:{l / w * 100:.1f}%">{table}</div>')


def summary_rows():
    """Ringkasan test set per model: {model: dict(mAP50, mAP50-95, mIoU, FPS, src)}."""
    rows = {}
    for m in ORDER:
        df = model_csv(m, 'summary.csv')
        if df is not None and not df.empty:
            s = df.iloc[0]
            pick = lambda pred: next((float(s[c]) for c in df.columns if pred(c)), None)
            rows[m] = {'mAP50': pick(lambda c: c == 'mask_mAP50'), 'mAP50-95': pick(lambda c: c == 'mask_mAP50-95'),
                       'mIoU': pick(lambda c: 'mIoU' in c), 'FPS': pick(lambda c: c.startswith('FPS_cpu')), 'src': 'test'}
        elif m == MAIN:
            rows[m] = dict(BASELINE_SUMMARY, src='baseline')
        else:
            rows[m] = {'mAP50': None, 'mAP50-95': None, 'mIoU': None, 'FPS': None, 'src': None}
    return rows


def table_html(rows):
    body = ''.join(
        f'<tr class="{"main" if m == MAIN else ""}"><td>{m}</td><td>{fmt(r["mAP50"], ".3f")}</td>'
        f'<td>{fmt(r["mAP50-95"], ".3f")}</td><td>{fmt(r["mIoU"], ".3f")}</td><td>{fmt(r["FPS"], ".1f")}</td></tr>'
        for m, r in rows.items())
    note = ' <span class="src">YOLO26n-seg: baseline</span>' if rows[MAIN]['src'] == 'baseline' else ''
    return (f'<div class="sec">HASIL TEST SET{note}</div><table class="tbl"><thead><tr><th>Model</th><th>mAP50</th>'
            f'<th>mAP50-95</th><th>mIoU</th><th>FPS CPU</th></tr></thead><tbody>{body}</tbody></table>')


def scatter_html(rows):
    head = '<div class="sec">AKURASI VS KECEPATAN</div>'
    pts = [(m, r['FPS'], r['mIoU']) for m, r in rows.items() if r['FPS'] is not None and r['mIoU'] is not None]
    if not pts:
        return head + '<p class="note">Belum ada pasangan FPS dan mIoU.</p>'
    w, h, l, r, tp, bt = 420, 210, 44, 16, 10, 34
    xmax = max(12, np.ceil(max(p[1] for p in pts) / 2) * 2)
    ylo = min(0.3, np.floor(min(p[2] for p in pts) * 10) / 10); yhi = max(0.7, np.ceil(max(p[2] for p in pts) * 10) / 10)
    X = lambda v: l + v / xmax * (w - l - r)
    Y = lambda v: tp + (yhi - v) / (yhi - ylo) * (h - tp - bt)
    grid = ''.join(f'<line x1="{l}" x2="{w - r}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" class="g"/>'
                   f'<text x="{l - 6}" y="{Y(v) + 4:.1f}" class="ax" text-anchor="end">{v:.1f}</text>'
                   for v in np.arange(ylo, yhi + 0.01, 0.1))
    grid += ''.join(f'<text x="{X(v):.1f}" y="{h - bt + 16}" class="ax" text-anchor="middle">{v:.0f}</text>'
                    for v in np.arange(0, xmax + 0.1, 2))
    dots = ''.join(f'<circle cx="{X(f):.1f}" cy="{Y(mi):.1f}" r="5" class="{"cur" if m == MAIN else "pt"}"/>'
                   f'<text x="{X(f) + (-8 if X(f) > w - 90 else 8):.1f}" y="{Y(mi) - 8:.1f}" class="lbl2" '
                   f'text-anchor="{"end" if X(f) > w - 90 else "start"}">{m}</text>' for m, f, mi in pts)
    axes = (f'<text x="{(l + w - r) / 2}" y="{h - 2}" class="ax" text-anchor="middle">FPS CPU</text>'
            f'<text x="10" y="{(tp + h - bt) / 2}" class="ax" text-anchor="middle" '
            f'transform="rotate(-90 10 {(tp + h - bt) / 2})">mIoU</text>')
    return head + f'<svg viewBox="0 0 {w} {h}" class="chart" role="img" aria-label="mIoU terhadap FPS CPU">{grid}{axes}{dots}</svg>'


# ---------- callback halaman Gambar ----------
def render_image_page(sample, model, kind, t, conf, view, classes):
    cls_idx = sorted(CLASSES.index(c) for c in classes)
    gt = sample['gt']
    has_gt = gt is not None
    view = view if has_gt else 'Overlay'
    img, sem, ms, n_inst = predict(sample, model, kind, t, conf)
    asli = sample['img']
    gt_img = overlay(asli, gt, cls_idx) if has_gt else empty_panel(asli.shape, 'Ground truth tidak tersedia')
    pred_img = error_view(img, gt, sem) if view == 'Error' else overlay(img, sem, cls_idx)
    if view == 'Error':
        legend = ('<div class="legend"><span><i style="background:#2ecc71"></i>benar</span>'
                  '<span><i style="background:#e74c3c"></i>false positive</span>'
                  '<span><i style="background:#3478f6"></i>false negative</span></div>')
    else:
        shown = set(np.unique(sem)) | (set(np.unique(gt)) if has_gt else set())
        legend = legend_html([k for k in sorted(shown) if 0 < k < N and k in cls_idx])
    return (asli, gt_img, pred_img, legend, metrics_html(ms, frame_miou(gt, sem), n_inst, model), bars_html(gt, sem),
            chart_html(model, kind), gr.update(value=view, interactive=has_gt))


# ---------- callback halaman Perbandingan Model ----------
def render_compare_page(sample, kind, t, conf, classes):
    cls_idx = sorted(CLASSES.index(c) for c in classes)
    asli, gt = sample['img'], sample['gt']
    outs = [asli, overlay(asli, gt, cls_idx) if gt is not None else empty_panel(asli.shape, 'Ground truth tidak tersedia')]
    titles = []
    for m in ORDER:
        key = SIM if (SIM_MODE and m == MAIN) else m   # mode simulasi mengisi slot model utama
        try:
            res = predict(sample, key, kind, t, conf)
        except gr.Error:   # satu bobot rusak tidak menggagalkan lima panel lain
            res = 'gagal'
        name = f'{m} (utama)' if m == MAIN else m
        if res is None or res == 'gagal':
            outs.append(empty_panel(asli.shape, 'Bobot belum tersedia' if res is None else 'Bobot gagal dimuat'))
            titles.append(f'{name}<span class="stat">mIoU {DASH} · {DASH} ms</span>')
            continue
        img, sem, ms, _ = res
        outs.append(overlay(img, sem, cls_idx))
        titles.append(f'{name}<span class="stat">mIoU {fmt(frame_miou(gt, sem), ".2f")} · {DASH if ms is None else f"{ms:.0f}"} ms frame → mask · {active_backend(key)}</span>')
    return [title(x, 'left') for x in titles] + outs


# ---------- callback halaman Video ----------
def write_mp4(frames, path, fps):
    h, w = frames[0].shape[:2]
    h2, w2 = h - h % 2, w - w % 2
    try:
        import imageio_ffmpeg
        wr = imageio_ffmpeg.write_frames(path, (w2, h2), fps=fps, codec='libx264', pix_fmt_out='yuv420p',
                                         quality=7, macro_block_size=2, output_params=['-g', '1'])  # semua keyframe: seek tepat
        wr.send(None)
        for f in frames:
            wr.send(np.ascontiguousarray(f[:h2, :w2]))
        wr.close()
    except ImportError:
        vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w2, h2))
        for f in frames:
            vw.write(cv2.cvtColor(f[:h2, :w2], cv2.COLOR_RGB2BGR))
        vw.release()


def file_url(p): return '/gradio_api/file=' + quote(str(p))


def video_html(a=None, b=None, fps=25, n=0):
    if a is None:
        empty = '<div class="vbox empty">Pilih klip lalu tekan Proses video</div>'
        players = f'<div>{title("ASLI")}{empty}</div><div>{title("PREDIKSI")}{empty}</div>'
    else:
        players = (f'<div>{title("ASLI")}<div class="vbox"><video id="vA" src="{file_url(a)}" data-fps="{fps}" '
                   f'data-n="{n}" muted playsinline preload="auto"></video></div></div>'
                   f'<div>{title("PREDIKSI")}<div class="vbox"><video id="vB" src="{file_url(b)}" muted playsinline '
                   f'preload="auto"></video></div></div>')
    dis = '' if a else ' disabled'
    return (f'<div class="vgrid">{players}</div><div class="transport">'
            f'<button id="vplay" class="vbtn" type="button" aria-label="Putar atau jeda"{dis}>Putar</button>'
            f'<input id="vseek" type="range" min="0" max="{max(n - 1, 0)}" value="0" step="1" aria-label="Posisi frame"{dis}>'
            f'<span id="vtime" class="mono">00:00 / 00:00</span></div>')


def line_chart(vals, ymax, label, ref=None, marker=False):
    w, h, l, r, tp, bt = 420, 170, 34, 12, 12, 26
    n = len(vals)
    X = lambda i: l + (i / max(n - 1, 1)) * (w - l - r)
    Y = lambda v: tp + (1 - v / ymax) * (h - tp - bt)
    step = ymax / 2 if ymax <= 10 else ymax / 4
    grid = ''.join(f'<line x1="{l}" x2="{w - r}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" class="g"/>'
                   f'<text x="{l - 6}" y="{Y(v) + 4:.1f}" class="ax" text-anchor="end">{v:.0f}</text>'
                   for v in np.arange(0, ymax + 1e-6, step))
    ticks = sorted({1, n} | set(range(20, n, 20)))
    grid += ''.join(f'<text x="{X(i - 1):.1f}" y="{h - 8}" class="ax" text-anchor="middle">{i}</text>' for i in ticks)
    pts = ' '.join(f'{X(i):.1f},{Y(v):.1f}' for i, v in enumerate(vals))
    extra = ''
    if ref is not None:
        extra += (f'<line x1="{l}" x2="{w - r}" y1="{Y(ref):.1f}" y2="{Y(ref):.1f}" class="ref"/>'
                  f'<text x="{w - r}" y="{Y(ref) + 16:.1f}" class="lbl2" text-anchor="end">real-time 40 ms (25 FPS)</text>')
    if marker:
        extra += f'<line class="vmark" data-x0="{X(0):.1f}" data-x1="{X(n - 1):.1f}" x1="{X(0):.1f}" x2="{X(0):.1f}" y1="{tp}" y2="{h - bt}"/>'
    return (f'<svg viewBox="0 0 {w} {h}" class="chart" role="img" aria-label="{label}">{grid}'
            f'<polyline points="{pts}" class="ln"/>{extra}</svg>')


def video_analysis(counts, times, fps_src, model, job_s):
    n = len(counts)
    avg = float(np.mean(times)) if times else None
    summ = ('<div class="metrics vsum">'
            f'<span class="ml">FRAME</span><span class="mv">{n}</span>'
            f'<span class="ml">RATA-RATA</span><span class="mv">{DASH if avg is None else f"{avg:.0f} ms"}</span>'
            f'<span class="ml">FPS FRAME → MASK</span><span class="mv">{DASH if avg is None else f"{1000 / avg:.1f}"}</span>'
            f'<span class="ml">FPS PROSES VIDEO</span><span class="mv">{n / job_s:.1f}</span>'
            f'<span class="ml">BACKEND</span><span class="mv">{active_backend(model)}</span>'
            f'<span></span><span class="note">Proses video termasuk baca, overlay, dan encoding · pemutaran {fps_src:g} fps</span></div>')
    inst = ('<div class="sec">INSTANCE PER FRAME</div>' +
            line_chart(counts, max(10, int(np.ceil(max(counts) / 5) * 5)), 'Jumlah instance per frame', marker=True))
    if times:
        tm = '<div class="sec">WAKTU PER FRAME <span class="src">ms</span></div>' + line_chart(
            times, max(60, int(np.ceil(max(times) / 20) * 20)), 'Waktu frame ke mask', ref=40)
    else:
        tm = '<div class="sec">WAKTU PER FRAME</div><p class="note">Waktu inferensi tidak diukur pada mode simulasi.</p>'
    return summ, inst, tm


def process_video(clip_label, upload, model, conf, classes, progress=gr.Progress()):
    started = time.perf_counter()
    cls_idx = sorted(CLASSES.index(c) for c in classes)
    if upload:
        cap = cv2.VideoCapture(upload)
        fps_src = cap.get(cv2.CAP_PROP_FPS) or 25
        frames = []
        while len(frames) < 150:
            ok, f = cap.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
        cap.release()
        gts = [None] * len(frames)
        if not frames:
            gr.Warning('Video tidak bisa dibaca.')
            return video_html(), '', '', '', ''
    else:
        frames, gts, fps_src = clip_frames(CLIPS[clip_label])
    out, counts, times, seen = [], [], [], set()
    tag = f'{zlib.crc32(str(upload or clip_label).encode())}_{int(time.time() * 1000)}'
    for i, (f, g) in enumerate(progress.tqdm(list(zip(frames, gts)), desc='Frame')):
        _, sem, ms, n_inst = predict({'id': f'vid_{tag}_{i}', 'img': f, 'gt': g}, model, 'Bersih', 0, conf, cache=False)
        out.append(overlay(f, sem, cls_idx))
        counts.append(n_inst)
        seen |= set(np.unique(sem).tolist())
        if ms is not None:
            times.append(ms)
    a, b = TMP / f'asli_{tag}.mp4', TMP / f'pred_{tag}.mp4'
    write_mp4(frames, str(a), fps_src)
    write_mp4(out, str(b), fps_src)
    summ, inst, tm = video_analysis(counts, times, fps_src, model, time.perf_counter() - started)
    legend = legend_html([k for k in sorted(seen) if 0 < k < N and k in cls_idx])
    return video_html(a, b, fps_src, len(frames)), legend, summ, inst, tm


# ---------- tampilan ----------
ICON = {
    'img': "<rect x='3' y='4' width='18' height='16' rx='2'/><circle cx='9' cy='10' r='2'/><path d='M21 17l-5-5-9 8'/>",
    'vid': "<rect x='2' y='6' width='14' height='12' rx='2'/><path d='M16 10l6-3v10l-6-3z'/>",
    'cmp': "<path d='M12 3l9 5-9 5-9-5z'/><path d='M3 13l9 5 9-5'/>",
}
icon_url = lambda k, c: ("url(\"data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' "
                         f"fill='none' stroke='{c}' stroke-width='1.6' stroke-linejoin='round'>" + ICON[k] + "</svg>\")")


def thumb_b64(img):
    t = cv2.resize(img, (96, 54), interpolation=cv2.INTER_AREA)
    return base64.b64encode(cv2.imencode('.jpg', cv2.cvtColor(t, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 80])[1]).decode()


CLIP_THUMBS = [thumb_b64(clip_frames(c)[0][0]) if c['frames'] is None else thumb_b64(read_rgb(c['frames'][0]))
               for c in CLIPS.values()]

CSS = """
:root, .gradio-container { --teal:#2aa6a6; --teal-d:#1a7a7a; --teal-dd:#145f5f; --orange:#f5a623; --orange-d:#e0901a;
  --ink:#1f2d3d; --muted:#5f7184; --line:#d7e6e8; --line-2:#e8f0f1; --mint:#e3f3f2; --bg:#eef7f8; --panel:#0f1b20;
  --slider-color:#2aa6a6 !important; --color-accent:#2aa6a6 !important; --color-accent-soft:#e3f3f2 !important;
  --checkbox-background-color-selected:#2aa6a6 !important; --checkbox-border-color-selected:#2aa6a6 !important;
  --radius:10px; --mono:'IBM Plex Mono',Consolas,monospace; --sans:'Poppins','Segoe UI',system-ui,sans-serif; }
body, .gradio-container { background:var(--bg) !important; color:var(--ink); font-family:var(--sans) !important; }
.gradio-container { max-width:none !important; padding:0 !important; overflow:clip !important; }  /* hidden mematikan sticky */
.gradio-container .main { padding:0 !important; max-width:none !important; }
.gradio-container .main > .wrap, .gradio-container main.contain { padding:0 !important; }
footer { display:none !important; }

/* ---------- shell + rail ---------- */
#shell { gap:0 !important; min-height:100vh; flex-wrap:nowrap !important; align-items:flex-start;
  background:linear-gradient(to right, var(--teal) 112px, transparent 112px); }  /* warna rail tetap menyambung sampai bawah */
#rail { background:var(--teal) !important; flex:0 0 112px !important; min-width:112px !important; max-width:112px;
  height:100vh; position:sticky; top:0; padding:24px 8px !important; border:none !important; border-radius:0 !important;
  box-shadow:none !important; }
#rail::before { content:'K6'; display:block; width:44px; height:44px; margin:0 auto 40px; border-radius:12px;
  background:rgba(255,255,255,.16); color:#fff; font:700 15px/44px var(--sans); text-align:center; letter-spacing:.04em; }
#rail .wrap { flex-direction:column; gap:10px; }
#rail label { flex-direction:column; justify-content:flex-start; background:transparent !important; border:none !important;
  color:#fff !important; border-radius:10px; padding:52px 2px 12px; font-size:12px; font-weight:500; text-align:center;
  position:relative; box-shadow:none !important; width:100%; line-height:1.3; cursor:pointer; transition:background .15s; }
#rail label:hover { background:rgba(255,255,255,.12) !important; }
#rail label::before { content:''; position:absolute; top:14px; left:50%; width:28px; height:28px; transform:translateX(-50%);
  background-size:contain; background-repeat:no-repeat; }
#rail label:nth-child(1)::before { background-image:""" + icon_url('img', 'white') + """; }
#rail label:nth-child(2)::before { background-image:""" + icon_url('vid', 'white') + """; }
#rail label:nth-child(3)::before { background-image:""" + icon_url('cmp', 'white') + """; }
#rail label.selected { background:#fff !important; color:var(--teal-d) !important; font-weight:600; }
#rail label.selected:nth-child(1)::before { background-image:""" + icon_url('img', '%231a7a7a') + """; }
#rail label.selected:nth-child(2)::before { background-image:""" + icon_url('vid', '%231a7a7a') + """; }
#rail label.selected:nth-child(3)::before { background-image:""" + icon_url('cmp', '%231a7a7a') + """; }
/* radio tersembunyi tapi tetap bisa difokus keyboard */
#rail input, .seg input, #view input, #cliplist input { position:absolute !important; opacity:0; width:1px; height:1px; pointer-events:none; }
#rail label:has(input:focus-visible), .seg label:has(input:focus-visible), #view label:has(input:focus-visible),
#cliplist label:has(input:focus-visible) { outline:2px solid var(--orange) !important; outline-offset:2px; }
button:focus-visible, input:focus-visible { outline:2px solid var(--orange) !important; outline-offset:2px; }

/* ---------- header ---------- */
#page { padding:28px 32px 40px !important; gap:24px !important; min-width:0 !important; }
.hdr { display:flex; justify-content:space-between; align-items:flex-end; gap:16px 32px; flex-wrap:wrap; }
.hdr .eyebrow { font-size:12px; font-weight:600; letter-spacing:.12em; text-transform:uppercase; color:var(--teal-d); margin-bottom:6px; }
.hdr h1 { font-size:clamp(24px, 2.3vw, 36px); font-weight:700; line-height:1.15; margin:0; color:var(--ink); letter-spacing:-.02em; }
.hdr p { margin:6px 0 0; color:var(--muted); font-size:15px; }
.hdr-meta { display:flex; gap:8px; flex-wrap:wrap; }
.pill { display:inline-flex; align-items:center; gap:8px; padding:6px 12px; border-radius:999px; background:#fff;
  border:1px solid var(--line); font-size:13px; font-weight:500; color:var(--ink); white-space:nowrap; }
.pill i { width:8px; height:8px; border-radius:50%; display:inline-block; }
.pill.ok { border-color:#bfe3dc; background:#effaf7; } .pill.ok i { background:#21a179; }
.pill.warn { border-color:#f6d9a6; background:#fff8ec; color:#7a4b00; } .pill.warn i { background:var(--orange); }

/* ---------- surface + kontrol ---------- */
.pagerow { gap:24px !important; flex-wrap:nowrap !important; align-items:stretch; }
.surface { background:#fff !important; border-radius:var(--radius); padding:24px !important; border:1px solid var(--line-2) !important;
  gap:16px !important; box-shadow:0 1px 2px rgba(31,45,61,.04) !important; }
.surface .block, .surface .form { border:none !important; box-shadow:none !important; background:transparent !important;
  padding:0 !important; overflow:visible !important; }
.side { min-width:300px !important; max-width:300px !important; flex:0 0 300px !important; }
.mainarea { min-width:0 !important; }
.lbl, .lslider [data-testid=block-info] { font-size:12px !important; font-weight:600 !important; letter-spacing:.1em;
  text-transform:uppercase; color:var(--teal-d) !important; }
.lbl { margin:8px 0 -8px; }
.surface, .surface label, .surface span, .surface p, .surface button, .surface input { color:var(--ink); }
.thumbs .grid-wrap { overflow:hidden !important; max-height:none !important; padding:0 !important; }
.thumbs .grid-container { grid-template-columns:repeat(3, 1fr) !important; gap:8px !important; padding:0 !important; }
.thumbs .gallery-item, .thumbs .thumbnail-item { width:100% !important; height:auto !important; aspect-ratio:1; min-width:0 !important; }
.thumbs .thumbnail-item { border-radius:8px; border:2px solid transparent; box-shadow:none !important; transition:border-color .15s; }
.thumbs .thumbnail-item:hover { border-color:var(--line); }
.thumbs .thumbnail-item.selected { border-color:var(--teal); box-shadow:0 0 0 2px var(--mint) !important; }
.thumbs .caption-label { display:none !important; }
.outline-btn { background:#fff !important; color:var(--teal-d) !important; border:1px dashed var(--teal) !important;
  box-shadow:none !important; font-weight:500; border-radius:8px !important; }
.outline-btn:hover { background:var(--mint) !important; }
/* dropdown model */
.surface .model-dd .container > .wrap { background:#fff !important; border:1px solid var(--line) !important; border-radius:8px !important;
  box-shadow:none !important; padding:0 8px 0 0 !important; }
.model-dd .secondary-wrap { display:flex; align-items:center; }
.model-dd .wrap-inner { padding:0 !important; }
.model-dd .container > .wrap:focus-within { border-color:var(--teal) !important; box-shadow:0 0 0 3px var(--mint) !important; }
.model-dd input { font-size:14px !important; font-weight:500; color:var(--ink) !important; background:transparent !important;
  padding:9px 4px 9px 12px !important; text-overflow:ellipsis; min-width:0; flex:1; }
.model-dd .icon-wrap { position:static !important; color:var(--teal-d) !important; width:18px; flex:0 0 18px; transform:none !important; }
/* gangguan: kontrol segmen */
.seg .wrap { display:grid !important; grid-template-columns:repeat(5, minmax(0, 1fr)); gap:2px; padding:3px;
  background:#f2f7f8; border:1px solid var(--line); border-radius:8px; }
.seg label { justify-content:center; border:none !important; border-radius:6px !important; padding:6px 0 !important;
  background:transparent !important; box-shadow:none !important; font-size:12.5px !important; min-width:0 !important;
  cursor:pointer; color:var(--muted) !important; }
.seg label:hover { color:var(--ink) !important; }
.seg label.selected { background:var(--teal) !important; color:#fff !important; font-weight:600; }
.seg label.selected span { color:#fff !important; }
.seg label span, #view label span { margin:0 !important; }
/* slider berlabel: "CONFIDENCE ........ 0.25" */
.lslider:not(.sub) { margin-top:8px !important; }
.lslider .head { display:flex; justify-content:space-between; align-items:center; margin-bottom:2px; }
.lslider [data-testid=block-info] { position:static !important; margin:0 !important; }
.lslider.sub [data-testid=block-info] { font-size:12.5px !important; letter-spacing:0; text-transform:none; color:var(--muted) !important;
  font-weight:500 !important; }
.lslider input[type=number] { font-family:var(--mono); font-size:14px; border:none !important; background:var(--mint) !important;
  border-radius:6px; text-align:center; width:58px !important; padding:3px 4px !important; box-shadow:none !important; color:var(--teal-dd) !important; }
.surface .min_value, .surface .max_value, .surface .reset-button { display:none !important; }
.surface input[type=range] { accent-color:var(--teal); }
/* pemilih kelas */
.surface .kelas { border:1px solid var(--line) !important; border-radius:8px !important; }
.kelas .label-wrap .icon { color:var(--teal-d) !important; }
.kelas .label-wrap { padding:10px 12px !important; font-size:14px; font-weight:500; }
.kelas > div:last-child, .kelas .accordion-content { padding:0 12px 10px !important; }
.kelas-btn { gap:14px !important; }
.kelas-btn button { background:none !important; border:none !important; color:var(--teal-d) !important; text-decoration:underline;
  padding:0 !important; box-shadow:none !important; min-width:0; flex:0 0 auto !important; font-size:13px; }
.kelas-cb .wrap { display:grid !important; grid-template-columns:1fr; gap:2px; }
.kelas-cb label { font-size:13.5px; padding:3px 0 !important; background:none !important; border:none !important; box-shadow:none !important; }
.kelas-cb label input { accent-color:var(--teal); }
.callout { display:flex; flex-direction:column; gap:4px; padding:12px 14px; border-radius:8px; background:#fff8ec;
  border:1px solid #f6d9a6; border-left:4px solid var(--orange); font-size:12.5px; line-height:1.5; color:#5c3a00; }
.callout b { font-size:13px; color:#7a4b00; }
.callout code { white-space:nowrap; font-family:var(--mono); font-size:11.5px; background:rgba(245,166,35,.15); padding:0 4px; border-radius:4px; }
.exec-gap { flex-grow:1; display:flex; flex-direction:column; justify-content:flex-end; }
.exec button, button.exec { background:var(--orange) !important; color:var(--ink) !important; border:none !important; font-size:16px;
  font-weight:600; width:100%; min-height:46px; border-radius:8px !important; box-shadow:0 2px 0 var(--orange-d) !important;
  transition:filter .15s, transform .05s; }
button.exec:hover:not(:disabled) { filter:brightness(1.05); }
button.exec:active:not(:disabled) { transform:translateY(1px); box-shadow:none !important; }
button.exec:disabled { background:#f7c97a !important; cursor:progress; box-shadow:none !important; }
.note { color:var(--muted); font-size:13px; margin:0; }

/* ---------- area hasil ---------- */
#view .wrap { display:inline-flex !important; gap:2px; padding:3px; background:#f2f7f8; border:1px solid var(--line); border-radius:8px; }
#view label { border:none !important; background:transparent !important; box-shadow:none !important; font-size:14px;
  padding:5px 18px !important; border-radius:6px !important; cursor:pointer; color:var(--muted) !important; }
#view label.selected { background:var(--teal) !important; color:#fff !important; font-weight:600; }
#view label.selected span { color:#fff !important; }
#view label:has(input:disabled) { opacity:.55; cursor:not-allowed; }
.vtitle { text-align:center; font-size:13px; font-weight:600; letter-spacing:.1em; color:var(--teal-d); margin-bottom:-4px;
  white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
.vtitle.left { text-align:left; font-size:14px; letter-spacing:.01em; color:var(--ink); }
.vtitle .stat { display:block; font-family:var(--mono); font-size:12px; font-weight:400; color:var(--muted); letter-spacing:0; margin-top:2px; }
.panels { gap:16px !important; flex-wrap:nowrap !important; }
.panels > .column { min-width:0 !important; flex:1 1 0 !important; gap:10px !important; }
.surface .vimg { aspect-ratio:16/9; border-radius:8px !important; overflow:hidden !important; background:#f4f9f9 !important;
  border:1px solid var(--line-2) !important; }
.vimg .image-container, .vimg .image-frame, .vimg button { height:100% !important; width:100% !important; padding:0 !important; }
.vimg img { width:100% !important; height:100% !important; object-fit:cover !important; }
.vimg .empty svg { color:#9fb9bf; }
.mainmodel .surface .vimg, .surface .mainmodel .vimg { outline:2px solid var(--orange); outline-offset:2px; }
.legend { display:flex; justify-content:center; flex-wrap:wrap; gap:8px; font-size:13.5px; min-height:32px; }
.legend span { display:flex; align-items:center; gap:8px; padding:4px 12px 4px 8px; border-radius:999px; background:#f4f9f9;
  border:1px solid var(--line-2); }
.legend i { width:12px; height:12px; border-radius:3px; display:inline-block; }
.analysis { gap:32px !important; margin-top:8px; padding-top:24px; border-top:1px solid var(--line-2); flex-wrap:nowrap !important; }
.analysis > div { min-width:0 !important; flex:1 1 0 !important; }
.analysis > div:first-child { flex:0 0 200px !important; }
.analysis.duo > div, .analysis.duo > div:first-child { flex:1 1 0 !important; }
.sec { font-size:12px; font-weight:600; letter-spacing:.1em; color:var(--teal-d); margin-bottom:14px; text-transform:uppercase; }
.src { font-family:var(--mono); font-size:11px; font-weight:400; color:var(--muted); letter-spacing:0; margin-left:6px;
  text-transform:none; background:#f2f7f8; padding:1px 6px; border-radius:4px; }
.metrics { display:grid; grid-template-columns:1fr; gap:4px; padding:16px 18px; background:var(--mint); border-radius:8px; }
.metrics .mv { margin-bottom:10px; } .metrics > :last-child { margin-bottom:0; }
.metrics.vsum .note { font-size:11.5px; }
.ml { font-size:11.5px; font-weight:600; letter-spacing:.1em; color:var(--teal-d); }
.mv { font-family:var(--mono); font-size:26px; font-weight:500; font-variant-numeric:tabular-nums; color:var(--ink); line-height:1.2; }
.bars { display:grid; gap:10px; }
.bar { display:grid; grid-template-columns:minmax(90px, 120px) 1fr 42px; align-items:center; gap:12px; font-size:14px; }
.bn { white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
.bt { background:#f0f5f6; border-radius:3px; }
.bt i { display:block; height:12px; border-radius:3px; }
.bv, .vals, .ax, .mono, .tbl td { font-family:var(--mono); font-variant-numeric:tabular-nums; }
.bv { text-align:right; font-size:13.5px; }
.chart { width:100%; overflow:visible; }
.chart .g { stroke:#e6eff1; } .chart .ax { font-size:11px; fill:var(--muted); } .chart .lbl2 { font-family:var(--mono); font-size:11px; fill:var(--ink); }
.chart .ln { fill:none; stroke:var(--teal); stroke-width:2; } .chart .pt { fill:var(--teal); } .chart .cur { fill:var(--orange); stroke:#fff; stroke-width:2; }
.chart .ref { stroke:var(--muted); stroke-dasharray:5 4; } .chart .vmark { stroke:var(--orange); stroke-width:2; }
.vals { display:flex; justify-content:space-between; font-size:12.5px; background:#f4f8f9; padding:6px 8px; border-radius:6px; margin-top:6px; }
.tbl { width:100%; border-collapse:collapse; font-size:14px; border:none !important; }
.tbl tr { border:none !important; }
.tbl th, .tbl td { border-left:none !important; border-right:none !important; border-top:none !important; background:transparent; }
.tbl th { text-align:right; color:var(--teal-d); font-weight:600; font-size:12px; letter-spacing:.04em; border-bottom:1px solid var(--line); padding:8px 10px; }
.tbl td { text-align:right; padding:9px 10px; border-bottom:1px solid var(--line-2); }
.tbl th:first-child, .tbl td:first-child { text-align:left; font-family:inherit; white-space:nowrap; }
.tbl tr.main td { background:var(--mint); } .tbl tr.main td:first-child { font-weight:600; box-shadow:inset 3px 0 var(--orange); }
/* ---------- video ---------- */
#cliplist .wrap { flex-direction:column; gap:8px; }
#cliplist label { display:flex !important; align-items:center; gap:12px; padding:6px 8px 6px 116px !important; min-height:66px;
  border:1px solid var(--line-2) !important; border-left:3px solid transparent !important; border-radius:8px !important; background:#fff !important;
  box-shadow:none !important; font-family:var(--mono); font-size:12.5px; position:relative; width:100%; cursor:pointer; }
#cliplist label:hover { background:#f7fbfb !important; }
#cliplist label::before { content:''; position:absolute; left:10px; top:6px; width:96px; height:54px; border-radius:4px; background-size:cover; }
#cliplist label.selected { background:var(--mint) !important; border-left-color:var(--teal) !important; color:var(--ink) !important; }
.vgrid { display:grid; grid-template-columns:repeat(2, minmax(0, 1fr)); gap:16px; }
.vgrid > div { display:flex; flex-direction:column; gap:10px; }
.vbox { aspect-ratio:16/9; border-radius:8px; overflow:hidden; background:#f4f9f9; }
.vbox video { width:100%; height:100%; object-fit:cover; display:block; }
.vbox.empty { display:flex; flex-direction:column; gap:10px; align-items:center; justify-content:center; color:var(--muted); font-size:14px;
  background:#f4f9f9; border:2px dashed #c7dee0; text-align:center; padding:16px; }
.vbox.empty::before { content:''; width:40px; height:40px; opacity:.7; background:center/contain no-repeat """ + icon_url('vid', '%236b7c8f') + """; }
.transport { display:flex; align-items:center; gap:16px; margin-top:12px; padding:8px 12px; background:#f4f9f9; border-radius:8px; }
.vbtn { border:none; color:#fff; background:var(--teal); border-radius:6px; padding:6px 18px; font-size:14px; font-weight:600;
  cursor:pointer; min-width:80px; }
.vbtn:disabled { background:#a9cfd0; cursor:not-allowed; }
#vseek { flex:1; accent-color:var(--teal); min-width:0; }
#vtime { font-size:14px; white-space:nowrap; color:var(--muted); }
/* ---------- loading ---------- */
.surface [data-testid=status-tracker]:not(.hide) { background:rgba(244,249,249,.72) !important; border-radius:8px; }
.surface [data-testid=status-tracker] .progress-text, .surface [data-testid=status-tracker] .meta-text { color:var(--teal-d) !important;
  font-family:var(--mono); font-size:12px; }
.surface [data-testid=status-tracker] .eta-bar { background:rgba(42,166,166,.18) !important; }
.toast-wrap, .toast-body { font-family:var(--sans) !important; }

/* ---------- layar sempit ---------- */
@media (max-width: 1280px) {
  .analysis { flex-wrap:wrap !important; }
  .analysis > div:first-child { flex:1 1 100% !important; }
  .metrics { grid-template-columns:auto minmax(0, 1fr); align-items:center; gap:8px 20px; }
  .metrics .mv { margin-bottom:0; }
}
@media (max-width: 1080px) {
  .pagerow { flex-wrap:wrap !important; }
  .side { min-width:0 !important; max-width:none !important; flex:1 1 100% !important; }
  .thumbs { max-width:360px; }
  .exec-gap { flex-grow:0; }
}
@media (max-width: 760px) {
  #shell { flex-direction:column !important; background:none; }
  #rail { position:sticky; top:0; z-index:20; height:auto; flex:0 0 auto !important; min-width:100% !important; max-width:none;
    width:100% !important; padding:8px !important; }
  #rail::before { display:none; }
  #rail .wrap { flex-direction:row; gap:6px; }
  #rail label { flex:1 1 0; padding:34px 4px 8px; font-size:12px; }
  #rail label::before { top:8px; width:22px; height:22px; }
  #page { padding:20px 16px 32px !important; }
  .surface { padding:16px !important; }
  .panels { flex-wrap:wrap !important; }
  .panels > .column { flex:1 1 100% !important; }
  .analysis > div { flex:1 1 100% !important; }
  .analysis.duo > div { flex:1 1 100% !important; }
  .metrics { grid-template-columns:repeat(3, auto); column-gap:24px; }
  .vgrid { grid-template-columns:1fr; }
  .hdr-meta .pill:not(.warn):not(.ok) { display:none; }
}
"""
CSS += ''.join(f'#cliplist label:nth-child({i + 1})::before {{ background-image:url(data:image/jpeg;base64,{b}); }}\n'
               for i, b in enumerate(CLIP_THUMBS))
CSS += ''.join(f'.kelas-cb label:nth-child({i + 1}) span::before {{ content:""; display:inline-block; width:12px; height:12px; '
               f'border-radius:2px; margin-right:8px; background:{HEX[i]}; vertical-align:-1px; }}\n' for i in range(N))

# Sinkronisasi dua video: vA jadi sumber waktu, vB dan penanda grafik mengikutinya.
SYNC_JS = """
<script>
(function () {
  const $ = id => document.getElementById(id);
  const pad = x => String(Math.floor(x)).padStart(2, '0');
  const clock = t => pad((t || 0) / 60) + ':' + pad((t || 0) % 60);
  const meta = a => ({ fps: +a.dataset.fps || 25, n: +a.dataset.n || 1 });
  function seekFrame(i) {
    const a = $('vA'), b = $('vB'); if (!a || !b) return;
    const { fps, n } = meta(a); i = Math.max(0, Math.min(n - 1, i));
    const t = (i + 0.5) / fps; a.currentTime = t; b.currentTime = t;
  }
  document.addEventListener('click', e => {
    if (!e.target.closest('#vplay')) return;
    const a = $('vA'), b = $('vB'); if (!a || !b) return;
    if (a.paused) {
      const { fps, n } = meta(a);
      if (a.ended || a.currentTime >= n / fps - 1 / fps) seekFrame(0);
      Promise.all([a.play(), b.play()]).catch(() => {});
    } else { a.pause(); b.pause(); b.currentTime = a.currentTime; }
  });
  document.addEventListener('input', e => { if (e.target.id === 'vseek') { const a = $('vA'), b = $('vB');
    if (a && b) { a.pause(); b.pause(); } seekFrame(+e.target.value); } });
  function tick() {
    const a = $('vA'), b = $('vB');
    if (a && b && a.readyState > 0) {
      const { fps, n } = meta(a);
      if (b.paused !== a.paused) a.paused ? b.pause() : b.play().catch(() => {});
      if (Math.abs(b.currentTime - a.currentTime) > (a.paused ? 0.001 : 0.08)) b.currentTime = a.currentTime;
      const i = Math.max(0, Math.min(n - 1, Math.floor(a.currentTime * fps + 1e-3)));
      const s = $('vseek'); if (s && document.activeElement !== s) s.value = i;
      const tm = $('vtime'); if (tm) tm.textContent = clock(a.currentTime) + ' / ' + clock(n / fps);
      const p = $('vplay'); if (p) p.textContent = a.paused ? 'Putar' : 'Jeda';
      document.querySelectorAll('.vmark').forEach(m => {
        const x = +m.dataset.x0 + (n > 1 ? i / (n - 1) : 0) * (+m.dataset.x1 - +m.dataset.x0);
        m.setAttribute('x1', x); m.setAttribute('x2', x); });
      window.__vsync = { frameA: i, frameB: Math.floor(b.currentTime * fps + 1e-3), tA: a.currentTime, tB: b.currentTime };
    }
    requestAnimationFrame(tick);
  }
  requestAnimationFrame(tick);
})();
</script>
"""
HEAD = ('<link rel="preconnect" href="https://fonts.googleapis.com"><link href="https://fonts.googleapis.com/css2?'
        'family=IBM+Plex+Mono:wght@400;500&family=Poppins:wght@400;500;600;700&display=swap" rel="stylesheet">' + SYNC_JS)
LIGHT = ("() => { for (const el of [document.documentElement, document.body, document.querySelector('.gradio-container')])"
         " el && el.classList.remove('dark'); }")


def kelas_label(c): return f'Kelas: {"Semua" if len(c) == N else len(c)} ({N})'


def class_picker():
    with gr.Accordion(kelas_label(CLASSES), open=False, elem_classes='kelas') as acc:
        with gr.Row(elem_classes='kelas-btn'):
            all_btn, none_btn = gr.Button('semua', size='sm'), gr.Button('tidak ada', size='sm')
        cb = gr.CheckboxGroup(CLASSES, value=CLASSES, label='Kelas', show_label=False, elem_classes='kelas-cb')
    cb.change(lambda c: gr.update(label=kelas_label(c)), cb, acc)
    all_btn.click(lambda: CLASSES, None, cb)
    none_btn.click(lambda: [], None, cb)
    return cb


def input_picker(state):
    gr.HTML('<div class="lbl">INPUT</div>')
    gal = gr.Gallery([(s['img'], s['id']) for s in SAMPLES], columns=3, rows=1, height=96, allow_preview=False,
                     show_label=False, object_fit='cover', elem_classes='thumbs', selected_index=0, buttons=[])
    up = gr.UploadButton('Upload gambar', file_types=['image'], elem_classes='outline-btn')

    def from_upload(f, cur):
        img = read_rgb(f)
        if img is None:
            gr.Warning('File bukan gambar yang bisa dibaca.')
            return cur
        return {'id': f'upload_{zlib.crc32(img.tobytes())}', 'img': img, 'gt': None}

    def pick(evt: gr.SelectData):
        return SAMPLES[evt.index]

    gal.select(pick, None, state)
    up.upload(from_upload, [up, state], state)


def perturb_picker():
    gr.HTML('<div class="lbl">GANGGUAN</div>')
    kind = gr.Radio(KINDS, value='Bersih', label='Gangguan', show_label=False, elem_classes='seg')
    strength = gr.Slider(0.1, 1, value=0.5, step=0.05, label='Intensitas', visible=False, elem_classes='lslider sub')
    kind.change(lambda k: gr.update(visible=k != 'Bersih'), kind, strength)
    return kind, strength


def conf_picker():
    return gr.Slider(0.05, 0.9, value=0.25, step=0.05, label='Confidence', elem_classes='lslider')


def model_picker():
    gr.HTML('<div class="lbl">MODEL</div>')
    return gr.Dropdown([(model_label(m), m) for m in MODELS], value=list(MODELS)[0], label='Model',
                       show_label=False, elem_classes='model-dd')


def busy(btn, fn, ins, outs, show_on=None):
    """Tombol eksekusi nonaktif dan berlabel 'Memproses…' selama memproses; kembali normal walau gagal."""
    label = btn.value
    btn.click(lambda: gr.update(interactive=False, value='Memproses…'), None, btn).then(fn, ins, outs, show_progress_on=show_on).then(
        lambda: gr.update(interactive=True, value=label), None, btn)


with gr.Blocks(title='Demo Segmentasi Laparoskopi') as demo:
    img_state, cmp_state = gr.State(SAMPLES[0]), gr.State(SAMPLES[0])
    with gr.Row(elem_id='shell'):
        rail = gr.Radio(['Gambar', 'Video', 'Perbandingan Model'], value='Gambar', label='Halaman', show_label=False,
                        elem_id='rail', container=False)
        with gr.Column(elem_id='page'):
            gr.HTML(header_html())

            # ---- Gambar ----
            with gr.Row(elem_classes='pagerow', equal_height=False) as page_img:
                with gr.Column(elem_classes=['surface', 'side'], scale=0):
                    input_picker(img_state)
                    model = model_picker()
                    kind, strength = perturb_picker()
                    conf = conf_picker()
                    classes = class_picker()
                    gr.HTML(sim_note(), elem_classes='exec-gap')
                    run = gr.Button('Jalankan prediksi', elem_classes='exec')
                with gr.Column(elem_classes=['surface', 'mainarea'], scale=1):
                    view = gr.Radio(['Overlay', 'Error'], value='Overlay', label='Mode tampilan', show_label=False, elem_id='view')
                    with gr.Row(elem_classes='panels'):
                        slots_img = []
                        for name in ('ASLI', 'GROUND TRUTH', 'PREDIKSI'):
                            with gr.Column():
                                gr.HTML(title(name))
                                slots_img.append(gr.Image(show_label=False, interactive=False, buttons=[],
                                                          elem_classes='vimg'))
                    legend = gr.HTML()
                    with gr.Row(elem_classes='analysis', equal_height=False):
                        metrics = gr.HTML()
                        bars = gr.HTML()
                        chart = gr.HTML()

            # ---- Video ----
            with gr.Row(elem_classes='pagerow', equal_height=False, visible=False) as page_vid:
                with gr.Column(elem_classes=['surface', 'side'], scale=0):
                    gr.HTML('<div class="lbl">KLIP TEST</div>')
                    clip = gr.Radio(list(CLIPS), value=list(CLIPS)[0], label='Klip test', show_label=False, elem_id='cliplist')
                    vid_up = gr.UploadButton('Upload video', file_types=['video'], elem_classes='outline-btn')
                    vid_up_state = gr.State(None)
                    vid_model = model_picker()
                    vid_conf = conf_picker()
                    vid_classes = class_picker()
                    gr.HTML(sim_note(), elem_classes='exec-gap')
                    vid_btn = gr.Button('Proses video', elem_classes='exec')
                with gr.Column(elem_classes=['surface', 'mainarea'], scale=1):
                    players = gr.HTML(video_html())
                    vid_legend = gr.HTML()
                    with gr.Row(elem_classes='analysis', equal_height=False):
                        vid_sum = gr.HTML()
                        vid_inst = gr.HTML()
                        vid_time = gr.HTML()

            # ---- Perbandingan Model ----
            with gr.Row(elem_classes='pagerow', equal_height=False, visible=False) as page_cmp:
                with gr.Column(elem_classes=['surface', 'side'], scale=0):
                    input_picker(cmp_state)
                    c_kind, c_strength = perturb_picker()
                    c_conf = conf_picker()
                    c_classes = class_picker()
                    gr.HTML(sim_note(), elem_classes='exec-gap')
                    cmp_btn = gr.Button('Bandingkan', elem_classes='exec')
                with gr.Column(elem_classes=['surface', 'mainarea'], scale=1):
                    cmp_titles, cmp_imgs = [], []
                    names = ['ASLI', 'GROUND TRUTH'] + [f'{m} (utama)' if m == MAIN else m for m in ORDER]
                    for row in range(2):
                        with gr.Row(elem_classes='panels'):
                            for col in range(3):
                                i = row * 3 + col
                                with gr.Column(elem_classes='mainmodel' if i == 2 else None):
                                    if i < 2:
                                        gr.HTML(title(names[i] + '<span class="stat">&nbsp;</span>', 'left'))
                                    else:
                                        cmp_titles.append(gr.HTML(title(names[i] + '<span class="stat">&nbsp;</span>', 'left')))
                                    cmp_imgs.append(gr.Image(show_label=False, interactive=False, buttons=[],
                                                             elem_classes='vimg'))
                    rows0 = summary_rows()
                    with gr.Row(elem_classes=['analysis', 'duo'], equal_height=False):
                        gr.HTML(table_html(rows0))
                        gr.HTML(scatter_html(rows0))

    pages = [page_img, page_vid, page_cmp]
    rail.change(lambda r: [gr.update(visible=r == n) for n in ('Gambar', 'Video', 'Perbandingan Model')], rail, pages)

    img_inputs = [img_state, model, kind, strength, conf, view, classes]
    img_outputs = slots_img + [legend, metrics, bars, chart, view]
    for ev in (img_state.change, model.change, kind.change, strength.release, conf.release, view.change, classes.change):
        ev(render_image_page, img_inputs, img_outputs)
    busy(run, render_image_page, img_inputs, img_outputs)

    cmp_inputs = [cmp_state, c_kind, c_strength, c_conf, c_classes]
    cmp_outputs = cmp_titles + cmp_imgs
    for ev in (cmp_state.change, c_kind.change, c_strength.release, c_conf.release, c_classes.change):
        ev(render_compare_page, cmp_inputs, cmp_outputs)
    busy(cmp_btn, render_compare_page, cmp_inputs, cmp_outputs)

    vid_up.upload(lambda f: f, vid_up, vid_up_state)
    clip.change(lambda c: None, clip, vid_up_state)   # memilih klip menggantikan unggahan
    busy(vid_btn, process_video, [clip, vid_up_state, vid_model, vid_conf, vid_classes],
         [players, vid_legend, vid_sum, vid_inst, vid_time], show_on=[players])

    demo.load(render_image_page, img_inputs, img_outputs)
    demo.load(render_compare_page, cmp_inputs, cmp_outputs)

if __name__ == '__main__':
    demo.launch(css=CSS, head=HEAD, js=LIGHT, theme=gr.themes.Base(), allowed_paths=[str(TMP)])

"""Per-class pixel IoU/Dice on three separate test protocols (not a pooled mAP)."""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import numpy as np
from PIL import Image

ROOT = Path('E:/Kuliah/Dataset/Fix_Data_FP_Biomedic')
CORE = tuple(i for i in range(13) if i not in (7, 8))
TARGET = {'cholec': None, 'lchemseg': 7, 'endoscapes': 8}
PROTOCOL = {'cholec': 'multiclass_semantic', 'lchemseg': 'binary_unflagged',
            'endoscapes': 'binary_positive_frames_only'}


@dataclass(frozen=True)
class Sample:
    image: Path
    mask: Path | None
    operation: str
    shape: tuple[int, int]
    positives: frozenset[int]


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def asset(root, relative, prefix):
    p = PurePosixPath(relative)
    if not relative or p.parts[:len(prefix)] != prefix or '..' in p.parts or '\\' in relative or ':' in relative:
        raise ValueError(f'Invalid test asset: {relative!r}')
    path = root / p
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def inventory(root):
    names = json.loads((root / 'mapping.json').read_bytes())['classes']
    if len(names) != 13 or len(set(names)) != 13 or (names[0], names[7], names[8]) != ('Black Background', 'Blood', 'Cystic Duct'):
        raise ValueError('Wrong project class mapping')
    rows = read_csv(root / 'manifest.csv')
    all_images = {r['image']: r for r in rows}
    if len(all_images) != len(rows):
        raise ValueError('Duplicate manifest image paths')
    splits, pixels = defaultdict(set), defaultdict(set)
    for r in rows:
        if r['split'] not in ('train', 'val', 'test') or not r['operation_id'] or not r['pixel_sha256']:
            raise ValueError(f'Invalid split/provenance: {r["image"]}')
        splits[r['source'], r['operation_id']].add(r['split'])
        pixels[r['pixel_sha256']].add(r['split'])
    if any(len(s) != 1 for s in splits.values()) or any(len(s) != 1 for s in pixels.values()):
        raise ValueError('Manifest contains an operation or duplicate image across splits')
    if splits['cholec', 'video12'] != {'test'}:
        raise ValueError('Expected the video12 test holdout')

    groups = {name: [] for name in TARGET}

    def add(source, r, mask, positive):
        im = asset(root, r['image'], ('images', 'test'))
        mask = None if mask is None else asset(root, mask, ('masks', 'semantic', 'test') if source == 'cholec'
                                                else ('masks', 'by_class', str(TARGET[source]), 'test'))
        if mask is not None and mask.stem != im.stem:
            raise ValueError(f'Image/mask keys disagree: {im}')
        groups[source].append(Sample(im, mask, r['operation_id'], (int(r['height']), int(r['width'])), frozenset(positive)))

    for r in rows:
        if r['split'] != 'test':
            continue
        if r['source'] == 'cholec' and r['usage'] == 'multiclass_yolo':
            if set(map(int, r['annotation_scope'].split())) != set(range(13)):
                raise ValueError('Partial annotation in the main test')
            add('cholec', r, r['semantic_mask'], map(int, r['positive_exact'].split()))
        elif r['source'] == 'endoscapes' and '8' in r['positive_exact'].split():
            if '8' not in r['annotation_scope'].split() or r['flags']:
                raise ValueError(f'Cystic Duct annotation requires review: {r["image"]}')
            masks = dict(x.split(':', 1) for x in r['exact_binary_masks'].split(';') if x)
            add('endoscapes', r, masks['8'], (8,))

    blood_keys = set()
    for b in read_csv(root / 'protocols/blood_eval.csv'):
        if b['split'] != 'test' or b['review_required'] != 'no':
            continue
        r = all_images[b['image']]
        positive = b['ground_truth'] == 'positive_mask'
        if (b['image'] in blood_keys or r['source'] != 'lchemseg' or r['split'] != 'test'
                or r['operation_id'] != b['case'] or r['frame_key'] != b['frame_key']
                or b['class_id'] != '7' or r['annotation_scope'] != '7' or r['flags'] or b['review_flags']
                or b['ground_truth'] not in ('positive_mask', 'verified_empty_source_shapes')
                or bool(b['positive_mask']) != positive or r['positive_exact'] != ('7' if positive else '')
                or r['exact_binary_masks'] != (f'7:{b["positive_mask"]}' if positive else '')):
            raise ValueError(f'Inconsistent Blood test annotation: {b["image"]}')
        blood_keys.add(b['image'])
        add('lchemseg', r, b['positive_mask'] or None, (7,) if positive else ())

    expected = set(CORE) | {7, 8}
    covered = {c for g, items in groups.items() for s in items for c in s.positives
               if c in (CORE if g == 'cholec' else (TARGET[g],))}
    if covered != expected or sum(s.operation == 'video12' for s in groups['cholec']) != 640:
        raise ValueError(f'Incomplete test protocol; missing classes: {sorted(expected-covered)}')
    return names, groups


def compose(shape, layers, classes, conf, target):
    result = np.zeros(shape, dtype=np.uint8 if target is None else bool)
    if layers is None:
        return result
    layers = np.asarray(layers)
    classes = np.asarray(classes)
    conf = np.asarray(conf)
    if layers.shape != (len(classes), *shape) or len(conf) != len(classes):
        raise ValueError('Prediction masks and original image shape do not match')
    if not np.isfinite(classes).all() or not np.isfinite(conf).all() or not np.isin(classes, np.arange(13)).all():
        raise ValueError('Invalid prediction classes or confidences')
    if target is None:
        for i in np.argsort(conf, kind='stable'):
            result[layers[i] > .5] = classes[i]
    else:
        for i in np.flatnonzero(classes == target):
            result |= layers[i] > .5
    return result


def counts(gt, pred, target):
    if gt.shape != pred.shape:
        raise ValueError('Ground truth and prediction shapes differ')
    if target is None:
        keep = gt != 255
        cm = np.bincount(gt[keep].astype(np.int64) * 13 + pred[keep], minlength=169).reshape(13, 13)
        tp = cm.diagonal()
        return np.column_stack((tp, cm.sum(0) - tp, cm.sum(1) - tp))
    stat = np.zeros((13, 3), dtype=np.int64)
    stat[target] = [np.count_nonzero(gt & pred), np.count_nonzero(~gt & pred), np.count_nonzero(gt & ~pred)]
    return stat


def scores(tp, fp, fn):
    if tp + fn == 0:
        return None, None
    return tp / (tp + fp + fn), 2 * tp / (2 * tp + fp + fn)


def ground_truth(sample, target):
    if sample.mask is None:
        if target is None or sample.positives:
            raise ValueError(f'Unexpected empty mask: {sample.image}')
        return np.zeros(sample.shape, bool)
    with Image.open(sample.mask) as im:
        gt = np.asarray(im)
    if gt.shape != sample.shape:
        raise ValueError(f'Wrong ground truth shape: {sample.mask}')
    observed = set(map(int, np.unique(gt)))
    if target is None:
        if gt.dtype != np.uint8 or observed - {255} != sample.positives or not observed <= {*range(13), 255}:
            raise ValueError(f'Wrong multiclass mask: {sample.mask}')
        return gt
    if not (observed <= {0, 1, 255} and observed - {0} and sample.positives == {target}):
        raise ValueError(f'Invalid binary positive mask: {sample.mask}')
    return gt != 0


def evaluate(model, names, groups, conf, imgsz, device):
    rows = []
    for source, items in groups.items():
        target = TARGET[source]
        stat = np.zeros((13, 3), dtype=np.int64)
        support = Counter()
        operations = defaultdict(set)
        for i, sample in enumerate(items, 1):
            gt = ground_truth(sample, target)
            result, = model.predict(str(sample.image), imgsz=imgsz, device=device, conf=conf, retina_masks=True,
                                    save=False, verbose=False)
            if tuple(result.orig_shape) != sample.shape:
                raise ValueError(f'Image and mask shapes differ: {sample.image}')
            if result.masks is None:
                pred = compose(sample.shape, None, [], [], target)
            else:
                pred = compose(sample.shape, result.masks.data.cpu().numpy(), result.boxes.cls.cpu().numpy(),
                               result.boxes.conf.cpu().numpy(), target)
            stat += counts(gt, pred, target)
            for c in sample.positives:
                support[c] += 1
                operations[c].add(sample.operation)
            if i % 100 == 0 or i == len(items):
                print(f'{source}: {i}/{len(items)}', flush=True)
        for c in CORE if target is None else (target,):
            tp, fp, fn = map(int, stat[c])
            iou, dice = scores(tp, fp, fn)
            rows.append(dict(class_id=c, class_name=names[c], source=source, protocol=PROTOCOL[source],
                             frames=len(items), positive_frames=support[c], positive_operations=len(operations[c]),
                             tp_pixels=tp, fp_pixels=fp, fn_pixels=fn, iou=iou, dice=dice))
    return sorted(rows, key=lambda r: r['class_id'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--weights', type=Path, help='Trusted Biomedic best.pt with 13 project class names')
    parser.add_argument('--out', type=Path, help='New CSV destination outside the source dataset')
    parser.add_argument('--inventory-only', action='store_true')
    parser.add_argument('--confirm-held-out', action='store_true',
                        help='Attest that none of the three test groups was used in training/tuning, including video12')
    parser.add_argument('--conf', type=float, default=.25, help='Choose before scoring test')
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--device', default='cpu', help='CPU or CUDA device index such as 0')
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    names, groups = inventory(root)
    for source, items in groups.items():
        ids = CORE if TARGET[source] is None else (TARGET[source],)
        print(f'{source}: {len(items)} frames / {len({s.operation for s in items})} operations; '
              f'positive frames by class: {dict((c, sum(c in s.positives for s in items)) for c in ids)}')
    if args.inventory_only:
        return
    if not args.weights or not args.out or not args.confirm_held_out:
        parser.error('Scoring requires --weights, --out and --confirm-held-out')
    if not 0 < args.conf < 1 or args.imgsz < 32:
        parser.error('Require 0 < --conf < 1 and --imgsz >= 32')
    weights, out = args.weights.resolve(strict=True), args.out.resolve()
    metadata = out.with_suffix('.json')
    if not weights.is_file() or weights.suffix.lower() != '.pt':
        parser.error('Use a trusted local .pt checkpoint')
    if out.suffix.lower() != '.csv' or out.is_relative_to(root) or out.exists() or metadata.exists():
        parser.error('--out must be a new .csv outside the dataset; adjacent .json must also be new')
    from ultralytics import YOLO, __version__
    with weights.open('rb') as f:
        digest = hashlib.file_digest(f, 'sha256').hexdigest()
    model = YOLO(str(weights))
    if model.task != 'segment' or model.names != dict(enumerate(names)):
        raise ValueError('Checkpoint is not a segmentation model with the exact 13 Biomedic class names/IDs')
    rows = evaluate(model, names, groups, args.conf, args.imgsz, args.device)
    if [r['class_id'] for r in rows] != list(range(13)) or not all(r['positive_frames'] and r['iou'] is not None for r in rows):
        raise RuntimeError('Incomplete evaluation result')
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('x', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with metadata.open('x', encoding='utf-8') as f:
        json.dump(dict(dataset=str(root), checkpoint=str(weights), checkpoint_sha256=digest,
                       held_out_provenance='operator attested, not verified from weights',
                       conf=args.conf, imgsz=args.imgsz, device=args.device, ultralytics=__version__,
                       note='Separate test protocols; no pooled macro score. Cystic Duct uses positive frames only.'),
                  f, indent=2, ensure_ascii=False)
    print(out)


if __name__ == '__main__':
    main()

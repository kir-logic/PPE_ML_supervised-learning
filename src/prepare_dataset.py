from __future__ import annotations
import argparse
import csv
import hashlib
import json
import random
import tempfile
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml
from PIL import Image, ImageOps, ImageDraw

CLASSES = ('hardhat', 'goggles', 'safety_vest')
ALIASES = {
    'hardhat': {'hardhat', 'helmet', 'safetyhelmet', 'protectivehelmet'},
    'goggles': {'goggles', 'safetygoggles', 'protectivegoggles', 'safetyglasses', 'protectiveeyewear'},
    'safety_vest': {'safetyvest', 'vest', 'reflectivevest', 'highvisibilityvest', 'hivisvest'},
}
EXT = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
QUOTA = {'train': 30, 'val': 10, 'test': 20}


def normalize(s):
    return ''.join(c for c in str(s).lower() if c.isalnum())


def find_label(path: Path):
    parts = list(path.parts)
    if 'images' in parts:
        i = len(parts) - 1 - parts[::-1].index('images')
        parts[i] = 'labels'
        candidate = Path(*parts).with_suffix('.txt')
        if candidate.exists():
            return candidate
    return None


def source_split(path: Path):
    for name in ('train', 'training', 'valid', 'val', 'test'):
        if name in path.parts:
            return 'val' if name in ('valid', 'val') else 'train' if name in ('train', 'training') else 'test'
    return 'unspecified'


def load_class_map(root: Path):
    yamls = list(root.rglob('data.yaml')) + list(root.rglob('dataset.yaml'))
    for y in yamls:
        try:
            config = yaml.safe_load(y.read_text(encoding='utf-8')) or {}
        except (OSError, yaml.YAMLError):
            continue
        names = config.get('names', {})
        names = dict(enumerate(names)) if isinstance(names, list) else names
        if not isinstance(names, dict):
            continue
        match = {}
        for index, name in names.items():
            for target, aliases in ALIASES.items():
                if normalize(name) in aliases:
                    match[int(index)] = target
        if set(match.values()) == set(CLASSES):
            return match, {str(k): str(v) for k,v in names.items()}, y
    raise ValueError('Не найден корректный data.yaml с классами Hardhat, Goggles, Safety-Vest. Проверить формат датасета и names.')


def dhash(im: Image.Image) -> int:
    small = im.convert('L').resize((9, 8), Image.Resampling.BILINEAR)
    arr = np.array(small, dtype=np.int16)
    bits = (arr[:, 1:] > arr[:, :-1]).flatten()
    result = 0
    for b in bits:
        result = (result << 1) | int(b)
    return result


def compute_box(parts, w, h):
    if len(parts) < 5:
        return None
    try:
        cx, cy, bw, bh = map(float, parts[1:5])
    except ValueError:
        return None
    if not all(np.isfinite(v) for v in (cx, cy, bw, bh)):
        return None
    x1 = int(max(0, (cx - bw/2) * w))
    y1 = int(max(0, (cy - bh/2) * h))
    x2 = int(min(w, (cx + bw/2) * w))
    y2 = int(min(h, (cy + bh/2) * h))
    if x2 <= x1 or y2 <= y1:
        return None
    return (x1,y1,x2,y2)


@dataclass
class Candidate:
    image: Path
    label: Path
    clazz: str
    box: tuple
    source_sha: str
    perceptual_hash: int
    source_partition: str
    width: int
    height: int


def scan(root, min_side):
    mapping, source_names, config = load_class_map(root)
    candidates = []
    image_files = sorted(p for p in root.rglob('*') if p.is_file() and p.suffix.lower() in EXT and 'images' in p.parts)
    images_with_labels = 0
    rejected = Counter()
    for p in image_files:
        label = find_label(p)
        if label is None:
            rejected['missing_annotation'] += 1
            continue
        try:
            with Image.open(p) as im:
                im = ImageOps.exif_transpose(im).convert('RGB')
                w,h = im.size
                ph = dhash(im)
            raw_sha = hashlib.sha256(p.read_bytes()).hexdigest()
            items = label.read_text(encoding='utf-8').splitlines()
        except (OSError, ValueError):
            rejected['unreadable'] += 1
            continue
        images_with_labels += 1
        best = {}
        for ln in items:
            parts = ln.split()
            if not parts:
                continue
            try:
                index = int(parts[0])
            except ValueError:
                continue
            clazz = mapping.get(index)
            if clazz is None:
                continue
            box = compute_box(parts, w, h)
            if not box:
                continue
            x1,y1,x2,y2 = box
            if min(x2-x1,y2-y1) < min_side:
                rejected['small_box'] += 1
                continue
            area = (x2-x1)*(y2-y1)
            if clazz not in best or area > best[clazz][0]:
                best[clazz] = (area, box)
        for clazz, (_, box) in best.items():
            candidates.append(Candidate(p,label,clazz,box,raw_sha,ph,source_split(p),w,h))
    counts = Counter(c.clazz for c in candidates)
    return candidates, counts, rejected, {'config_file': str(config), 'source_classes': source_names,
        'source_images': len(image_files), 'labeled_images': images_with_labels}


def select(candidates, quota, seed, near_duplicate_threshold, strategy):
    rng = random.Random(seed)
    class_pools = {}
    for cl in CLASSES:
        pool = [c for c in candidates if c.clazz == cl]
        rng.shuffle(pool)
        class_pools[cl] = pool
    selected = []
    # Same full original image must never cross partitions; also use dHash as a near-duplicate guard.
    image_assignment = {}
    partition_hashes = defaultdict(set)
    used_for_class = set()
    for split in ('test','val','train'):
        for cl in sorted(CLASSES, key=lambda x: len(class_pools[x])):
            required = quota[split]
            options = class_pools[cl]
            # Prefer images already assigned to this partition, then unseen images;
            # optionally keep original annotation split.
            options = sorted(options, key=lambda c: (image_assignment.get(c.source_sha) != split,
                c.source_partition != split if strategy == 'original' else False))
            count = 0
            for c in options:
                key = (c.source_sha, cl)
                if key in used_for_class:
                    continue
                assigned = image_assignment.get(c.source_sha)
                if assigned is not None and assigned != split:
                    continue
                if strategy == 'original' and c.source_partition != split:
                    continue
                if assigned is None and any((c.perceptual_hash ^ ph).bit_count() <= near_duplicate_threshold
                    for other, hashes in partition_hashes.items() if other != split for ph in hashes):
                    continue
                selected.append((split,c))
                image_assignment[c.source_sha] = split
                partition_hashes[split].add(c.perceptual_hash)
                used_for_class.add(key)
                count += 1
                if count == required:
                    break
            if count < required:
                raise ValueError(f'Недостаточно пригодных уникальных объектов {cl} для {split}: '
                    f'{count}/{required}. Попробуйте --min-side 12, --near-duplicate-threshold 0 '
                    f'или --split-strategy resplit, либо другой набор данных.')
    return selected


def crop_square(img, box, pad_fraction=.18, side=224):
    x1,y1,x2,y2 = box
    cx,cy = (x1+x2)/2,(y1+y2)/2
    square = max(x2-x1,y2-y1) * (1+2*pad_fraction)
    left,top = round(cx-square/2), round(cy-square/2)
    right,bottom = round(cx+square/2), round(cy+square/2)
    # Add neutral padding to preserve content and avoid negative crop coordinates.
    new = Image.new('RGB', (max(1,right-left),max(1,bottom-top)), (128,128,128))
    region = img.crop((max(0,left),max(0,top),min(img.width,right),min(img.height,bottom)))
    new.paste(region, (max(0,-left), max(0,-top)))
    return new.resize((side,side),Image.Resampling.BICUBIC)


def create_contact_sheet(output, rows):
    tiles = []
    for cl in CLASSES:
        cls_rows = [r for r in rows if r['class'] == cl and r['split'] == 'train'][:5]
        for r in cls_rows:
            with Image.open(output / r['crop_path']) as im:
                tiles.append((cl, im.copy().resize((135,135))))
    if not tiles:
        return
    canvas=Image.new('RGB',(5*150,3*165),(248,250,252))
    draw=ImageDraw.Draw(canvas)
    for i,(cl,im) in enumerate(tiles):
        row,col=divmod(i,5)
        x,y=col*150+7,row*165+5
        canvas.paste(im,(x,y))
        draw.text((x,y+138),cl,fill=(25,39,55))
    canvas.save(output/'preview.jpg',quality=92)


def prepare(dataset, output, seed=42, min_side=18, near_duplicate_threshold=3,
            split_strategy='resplit', pad_fraction=.18):
    dataset=Path(dataset).expanduser().resolve()
    output=Path(output).expanduser().resolve()
    work=None
    if not dataset.exists():
        raise FileNotFoundError(f'Не найден архив/каталог {dataset}. Скачайте датасет по ссылке из README.')
    if dataset.is_file():
        if dataset.suffix.lower() != '.zip':
            raise ValueError('Ожидается .zip или распакованная папка YOLO')
        work=tempfile.TemporaryDirectory(prefix='ppe_zip_')
        root=Path(work.name)
        with zipfile.ZipFile(dataset) as z:
            for member in z.infolist():
                target=(root/member.filename).resolve()
                if root not in target.parents and target != root:
                    raise ValueError('Недопустимый путь в ZIP')
            z.extractall(root)
    else:
        root=dataset
    try:
        candidates, counts, discarded, source_meta = scan(root, min_side)
        print('После фильтрации:', dict(counts))
        selected=select(candidates, QUOTA, seed, near_duplicate_threshold, split_strategy)
        output.mkdir(parents=True,exist_ok=True)
        for split in QUOTA:
            for cl in CLASSES:
                d=output/split/cl
                d.mkdir(parents=True,exist_ok=True)
                for old in d.glob('*.jpg'):
                    old.unlink()
        rows=[]
        for split,c in selected:
            filename=f'{c.clazz}_{len([r for r in rows if r["class"]==c.clazz and r["split"]==split]):03d}_{c.source_sha[:12]}.jpg'
            out_file=output/split/c.clazz/filename
            with Image.open(c.image) as im:
                im=ImageOps.exif_transpose(im).convert('RGB')
                crop_square(im,c.box,pad_fraction).save(out_file,quality=95)
            rows.append({'split':split,'class':c.clazz,'crop_path':str(out_file.relative_to(output)),
                'source_image':str(c.image.relative_to(root)), 'source_sha256':c.source_sha,
                'source_split':c.source_partition, 'bbox_xyxy':json.dumps(c.box),
                'perceptual_hash':f'{c.perceptual_hash:016x}'})
        with (output/'manifest.csv').open('w',newline='',encoding='utf-8-sig') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]))
            writer.writeheader();writer.writerows(rows)
        summary={'status':'prepared','source': 'PPE Dataset (Roboflow) или совместимый набор YOLO',
            'source_dataset': str(dataset), 'source_url':'https://universe.roboflow.com/new-workspace-3vkx1/ppe-a2ird/dataset/1',
            'seed':seed,'target_classes':list(CLASSES),'quota_per_class':QUOTA,
            'counts_per_class_after_filtering':dict(counts), 'discarded':dict(discarded),
            'selected':{sp:dict(Counter(r['class'] for r in rows if r['split']==sp)) for sp in QUOTA},
            'min_side_px':min_side,'near_duplicate_threshold_dhash':near_duplicate_threshold,
            'split_strategy':split_strategy,'source_info':source_meta,
            'caution':'dHash не гарантирует отсутствие всех похожих кадров/сцен; требуется ручная проверка источника.'}
        (output/'dataset_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
        create_contact_sheet(output,rows)
        print('Готово:',output,'; изображений:',len(rows))
        return summary
    finally:
        if work: work.cleanup()


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',required=True,help='YOLO ZIP или распакованный каталог')
    p.add_argument('--output',default='data/processed')
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--min-side',type=int,default=18)
    p.add_argument('--near-duplicate-threshold',type=int,default=3)
    p.add_argument('--split-strategy',choices=['resplit','original'],default='resplit')
    p.add_argument('--pad-fraction',type=float,default=.18)
    a=p.parse_args()
    prepare(a.dataset,a.output,a.seed,a.min_side,a.near_duplicate_threshold,a.split_strategy,a.pad_fraction)

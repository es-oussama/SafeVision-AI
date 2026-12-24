"""Read-only audit of a local YOLO detection YAML/root/ZIP; never imports a model.

Missing/empty labels are unreviewed, not confirmed negative images. Exact hashes
describe duplicate files/pixels; perceptual pairs are candidates for human review.
No archive extraction, label repair, ground truth generation, or accuracy metric.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import stat
import struct
import warnings
import zipfile

IMAGE_SUFFIXES = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp'}
VERSION = 'local_yolo_detection_audit_v1'


def file_sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _scalar(value):
    value = value.strip()
    if not value or value.lower() in ('null', '~'):
        return None
    if value.startswith(('!', '&', '*', '|', '>')):
        raise ValueError('Advanced YAML constructs are unsupported; use plain YOLO data YAML.')
    if value[0] in ('"', "'"):
        return ast.literal_eval(value)
    if value.startswith('[') and value.endswith(']'):
        return [_scalar(part) for part in next(csv.reader([value[1:-1]], skipinitialspace=True))]
    if value.startswith('{') and value.endswith('}'):
        return {_scalar(part.split(':', 1)[0]): _scalar(part.split(':', 1)[1])
                for part in next(csv.reader([value[1:-1]], skipinitialspace=True))}
    if re.fullmatch(r'[+-]?\d+', value):
        return int(value)
    return value


def parse_data_yaml(text):
    """Parse the plain, deliberately small YOLO YAML subset without PyYAML/Torch.

    Supports path/nc, scalar or block/inline split lists, and names lists/maps.
    Download commands and unrelated keys are ignored, never executed.
    """
    result, parent = {}, None
    for number, original in enumerate(text.lstrip('\ufeff').splitlines(), 1):
        # A comment starts only outside quoted scalars.
        quote, escaped, clean = None, False, []
        for char in original:
            if char == '#' and quote is None:
                break
            clean.append(char)
            if char == '\\' and quote == '"' and not escaped:
                escaped = True
                continue
            if char in ('"', "'") and not escaped:
                quote = None if quote == char else char if quote is None else quote
            escaped = False
        line = ''.join(clean).strip()
        if not line or line in ('---', '...'):
            continue
        top = re.fullmatch(r'([A-Za-z_]\w*)\s*:\s*(.*)', line)
        if top and not original[:1].isspace():
            key, value = top.groups()
            parent = key
            if key not in {'path', 'train', 'val', 'test', 'names', 'nc'}:
                continue
            if key in result:
                raise ValueError(f'Duplicate YAML key {key!r} at line {number}.')
            result[key] = _scalar(value) if value else None
            continue
        if parent not in {'names', 'train', 'val', 'test'}:
            continue
        if line.startswith('- '):
            if result[parent] is None:
                result[parent] = []
            if not isinstance(result[parent], list):
                raise ValueError(f'Mixed YAML list/map at line {number}.')
            result[parent].append(_scalar(line[2:]))
        elif parent == 'names' and re.match(r'^\d+\s*:', line):
            key, value = line.split(':', 1)
            if result[parent] is None:
                result[parent] = {}
            if not isinstance(result[parent], dict) or int(key) in result[parent]:
                raise ValueError(f'Invalid/duplicate class map at line {number}.')
            result[parent][int(key)] = _scalar(value)
        else:
            raise ValueError(f'Unsupported YOLO YAML syntax at line {number}.')
    return result


def safe_member(name):
    path = PurePosixPath(name.replace('\\', '/'))
    if path.is_absolute() or '..' in path.parts or re.match(r'^[A-Za-z]:', str(path)):
        return None
    return path.as_posix().removeprefix('./')


class Source:
    def __init__(self, path, yaml_member=None, root_override=None):
        self.path = Path(path).resolve(strict=True)
        self.archive = zipfile.ZipFile(self.path) if self.path.suffix.lower() == '.zip' else None
        self.issues, self.members, self.config = [], {}, {}
        self.yaml_name, self.yaml_text = None, None
        if self.archive:
            for info in self.archive.infolist():
                if info.is_dir():
                    continue
                name = safe_member(info.filename)
                if name is None or stat.S_ISLNK(info.external_attr >> 16):
                    self.issues.append(('unsafe_archive_entry', info.filename))
                    continue
                if name in self.members:
                    self.issues.append(('duplicate_archive_member', name))
                    continue
                self.members[name] = info
            candidates = [name for name in self.members if PurePosixPath(name).name in ('data.yaml', 'data.yml')]
            if yaml_member:
                self.yaml_name = safe_member(yaml_member)
            elif 'data.yaml' in candidates:
                self.yaml_name = 'data.yaml'
            elif len(candidates) == 1:
                self.yaml_name = candidates[0]
            elif candidates:
                raise ValueError('Several data YAML members; select --yaml-member explicitly.')
            self.prefix = str(PurePosixPath(self.yaml_name).parent) if self.yaml_name else '.'
            self.prefix = '' if self.prefix == '.' else self.prefix + '/'
            self.files = {name[len(self.prefix):] for name in self.members if name.startswith(self.prefix)}
            self.root = None
            if self.yaml_name:
                self.yaml_text = self.archive.read(self.members[self.yaml_name]).decode('utf-8-sig')
        else:
            yaml_path = self.path if self.path.is_file() else next(
                (self.path / name for name in ('data.yaml', 'data.yml') if (self.path / name).is_file()), None)
            if yaml_path and yaml_path.suffix.lower() not in ('.yaml', '.yml'):
                raise ValueError('Input must be a YOLO YAML, dataset directory, or ZIP.')
            initial_root = yaml_path.parent if yaml_path else self.path
            if yaml_path:
                self.yaml_text = yaml_path.read_text(encoding='utf-8-sig')
                self.yaml_name = str(yaml_path)
                self.config = parse_data_yaml(self.yaml_text)
            declared = self.config.get('path')
            resolved = (initial_root / str(declared)).resolve() if declared else initial_root
            self.root = Path(root_override).resolve(strict=True) if root_override else resolved
            if not self.root.is_dir():
                raise ValueError(f'Declared dataset root unavailable: {self.root}. Use --root-override for a relocated dataset.')
            self.files = set()
            for folder, directories, filenames in os.walk(self.root, followlinks=False):
                directories[:] = [name for name in directories if name not in {'.git', '.venv', 'node_modules', '__pycache__'}
                                  and not (Path(folder) / name).is_symlink()]
                for name in filenames:
                    path = Path(folder) / name
                    if path.is_symlink() or not path.resolve().is_relative_to(self.root):
                        self.issues.append(('unsafe_filesystem_entry', str(path)))
                        continue
                    self.files.add(path.relative_to(self.root).as_posix())
        if self.yaml_text and not self.config:
            self.config = parse_data_yaml(self.yaml_text)

    def open(self, name):
        return self.archive.open(self.members[self.prefix + name]) if self.archive else (self.root / name).open('rb')

    def read(self, name):
        with self.open(name) as stream:
            return stream.read()

    def close(self):
        if self.archive:
            self.archive.close()


def label_path(image):
    parts = list(PurePosixPath(image).parts)
    if 'images' in parts:
        parts[len(parts) - 1 - parts[::-1].index('images')] = 'labels'
        return PurePosixPath(*parts).with_suffix('.txt').as_posix()
    return PurePosixPath(image).with_suffix('.txt').as_posix()


def image_metrics(content, pixels, near):
    from PIL import Image, ImageOps
    with warnings.catch_warnings():
        warnings.simplefilter('error', Image.DecompressionBombWarning)
        with Image.open(io.BytesIO(content)) as original:
            rgb = ImageOps.exif_transpose(original).convert('RGB')
            rgb.load()
            width, height = rgb.size
            pixel_hash = hashlib.sha256(struct.pack('>II', width, height) + rgb.tobytes()).hexdigest() if pixels else None
            dhash = None
            if near:
                values = list(rgb.convert('L').resize((9, 8), Image.Resampling.LANCZOS).tobytes())
                bits = [values[y * 9 + x] > values[y * 9 + x + 1] for y in range(8) for x in range(8)]
                dhash = sum(int(bit) << index for index, bit in enumerate(bits))
            return width, height, pixel_hash, dhash


def audit_dataset(source, *, names=None, nc=None, pixel_hash=False, near_hamming=None,
                  max_near_pairs=1000, tolerance=1e-6):
    """Audit labels/hashes in memory. All findings describe files, not detector accuracy."""
    flags, records, split_files = [], [], {}

    def flag(code, path='', split='', line=None, detail='', severity='review'):
        flags.append({'code': code, 'severity': severity, 'split': split, 'path': path, 'line': line, 'detail': detail})

    for code, path in source.issues:
        flag(code, path, severity='error')
    raw_names = names if names is not None else source.config.get('names')
    if isinstance(raw_names, list):
        class_names = {index: str(value) for index, value in enumerate(raw_names)}
    elif isinstance(raw_names, dict):
        class_names = {int(key): str(value) for key, value in raw_names.items()}
    else:
        class_names = {}
    declared_nc = nc if nc is not None else source.config.get('nc')
    if declared_nc is None and class_names:
        declared_nc = len(class_names)
    if declared_nc is not None:
        declared_nc = int(declared_nc)
        if declared_nc <= 0:
            raise ValueError('nc must be positive.')
    if class_names and set(class_names) != set(range(declared_nc)):
        flag('noncontiguous_or_missing_class_names', detail=str(class_names), severity='error')
    if len(set(class_names.values())) != len(class_names):
        flag('duplicate_class_name', detail=str(class_names))
    if declared_nc is None:
        flag('class_schema_unknown', detail='Class range cannot be checked without names/nc.')

    def resolve_spec(spec, split):
        selected = set()
        for entry in spec if isinstance(spec, list) else [spec]:
            normalized = safe_member(str(entry))
            if normalized is None:
                if not source.archive and Path(str(entry)).is_absolute():
                    try:
                        normalized = Path(str(entry)).resolve().relative_to(source.root).as_posix()
                    except ValueError:
                        normalized = None
                if normalized is None:
                    flag('external_split_path_unsupported', str(entry), split, severity='error')
                    continue
            normalized = normalized.rstrip('/')
            if normalized.endswith('.txt') and normalized in source.files:
                for line in source.read(normalized).decode('utf-8-sig').splitlines():
                    if not line.strip():
                        continue
                    candidate = str(PurePosixPath(normalized).parent / line.strip())
                    candidate = safe_member(candidate)
                    if candidate in source.files and PurePosixPath(candidate).suffix.lower() in IMAGE_SUFFIXES:
                        selected.add(candidate)
                    else:
                        flag('missing_or_external_image_in_split_list', normalized, split, detail=line.strip(), severity='error')
            else:
                found = {name for name in source.files if PurePosixPath(name).suffix.lower() in IMAGE_SUFFIXES
                         and (name == normalized or name.startswith(normalized + '/'))}
                if not found:
                    flag('split_has_no_images', normalized, split, severity='error')
                selected.update(found)
        return selected

    for split in ('train', 'val', 'test'):
        spec = source.config.get(split)
        if spec:
            split_files[split] = resolve_spec(spec, split)
            continue
        aliases = ('val', 'valid') if split == 'val' else (split,)
        inferred = {name for name in source.files if PurePosixPath(name).suffix.lower() in IMAGE_SUFFIXES
                    and any(name.startswith(f'{alias}/images/') or name.startswith(f'images/{alias}/') for alias in aliases)}
        if inferred:
            split_files[split] = inferred
            flag('split_inferred_from_directories', split=split, detail='No corresponding YAML split was declared.')
    if not split_files:
        split_files['unsplit'] = {name for name in source.files if PurePosixPath(name).suffix.lower() in IMAGE_SUFFIXES}
        flag('split_membership_unknown', detail='No YOLO train/val/test layout was found.')

    matched_labels, declared_classes = set(), set(range(declared_nc)) if declared_nc else None
    for split, images in split_files.items():
        for path in sorted(images):
            target = label_path(path)
            row = {'split': split, 'image': path, 'label': target, 'sha256': None, 'size_bytes': None,
                   'width': None, 'height': None, 'pixel_sha256': None, 'dhash64': None,
                   'label_sha256': None, 'label_state': 'missing_unknown', 'label_rows': 0,
                   'valid_boxes': 0, 'classes': {}, 'annotation_signature': None}
            records.append(row)
            try:
                content = source.read(path)
                row['size_bytes'], row['sha256'] = len(content), hashlib.sha256(content).hexdigest()
                if pixel_hash or near_hamming is not None:
                    row['width'], row['height'], row['pixel_sha256'], row['dhash64'] = image_metrics(content, pixel_hash, near_hamming is not None)
            except Exception as exc:  # Decoder/CRC errors must be reported per image, not suppress the audit.
                flag('image_unreadable_or_decode_failed', path, split, detail=f'{type(exc).__name__}: {exc}', severity='error')
            if target not in source.files:
                flag('missing_label_unknown', path, split, detail='Not a confirmed negative; review required.')
                continue
            matched_labels.add(target)
            label_bytes = source.read(target)
            row['label_sha256'] = hashlib.sha256(label_bytes).hexdigest()
            try:
                lines = label_bytes.decode('utf-8-sig').splitlines()
            except UnicodeDecodeError as exc:
                row['label_state'] = 'unreadable'
                flag('label_not_utf8', target, split, detail=str(exc), severity='error')
                continue
            nonempty = [(number, line.strip()) for number, line in enumerate(lines, 1) if line.strip()]
            row['label_state'] = 'present' if nonempty else 'empty_unreviewed'
            if not nonempty:
                flag('empty_label_unreviewed', target, split, detail='May be an intentional background; human review is not available.')
            boxes, counts, seen, geometry = [], Counter(), set(), {}
            for number, line in nonempty:
                row['label_rows'] += 1
                fields = line.split()
                if len(fields) != 5:
                    flag('detection_label_column_count', target, split, number, f'Expected 5, found {len(fields)}; segmentation/pose not audited.', 'error')
                    continue
                try:
                    values = tuple(float(value) for value in fields)
                except ValueError:
                    flag('nonnumeric_label_value', target, split, number, severity='error')
                    continue
                if not all(math.isfinite(value) for value in values):
                    flag('nonfinite_label_value', target, split, number, severity='error')
                    continue
                cls, x, y, width, height = values
                invalid = False
                if cls != int(cls) or cls < 0 or (declared_classes is not None and int(cls) not in declared_classes):
                    flag('invalid_class_id', target, split, number, str(cls), 'error')
                    invalid = True
                if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < width <= 1 and 0 < height <= 1):
                    flag('invalid_normalized_box', target, split, number, str(values[1:]), 'error')
                    invalid = True
                if min(x - width / 2, y - height / 2) < -tolerance or max(x + width / 2, y + height / 2) > 1 + tolerance:
                    flag('box_corners_outside_image', target, split, number, str(values[1:]), 'error')
                    invalid = True
                if invalid:
                    continue
                canonical = (int(cls), x, y, width, height)
                if canonical in seen:
                    flag('duplicate_label_row', target, split, number, 'Repeated numeric class and box; do not remove without review.')
                if canonical[1:] in geometry and geometry[canonical[1:]] != canonical[0]:
                    flag('same_box_multiple_classes', target, split, number, 'Same numeric box has different classes; inspect the image.')
                seen.add(canonical)
                geometry[canonical[1:]] = canonical[0]
                boxes.append(canonical)
                counts[int(cls)] += 1
            row['valid_boxes'] = len(boxes)
            row['classes'] = dict(counts)
            row['annotation_signature'] = hashlib.sha256(json.dumps(sorted(boxes), separators=(',', ':')).encode()).hexdigest()

    for path in sorted(source.files):
        if PurePosixPath(path).suffix.lower() == '.txt' and 'labels' in PurePosixPath(path).parts and path not in matched_labels:
            flag('orphan_label_without_selected_image', path, detail='No matching selected image; inspect split configuration.')
    duplicate_groups = []
    for field, kind in (('sha256', 'identical_file_bytes'), ('pixel_sha256', 'identical_decoded_rgb')):
        grouped = defaultdict(list)
        for row in records:
            if row[field]:
                grouped[row[field]].append(row)
        for digest, items in grouped.items():
            if len(items) < 2:
                continue
            across = len({item['split'] for item in items}) > 1
            signatures = {(item['label_state'], item['annotation_signature']) for item in items}
            group = {'kind': kind, 'sha256': digest, 'cross_split': across,
                     'annotation_states_or_boxes_differ': len(signatures) > 1,
                     'items': [{'split': item['split'], 'image': item['image'], 'label': item['label']} for item in items]}
            duplicate_groups.append(group)
            flag('exact_duplicate_cross_split' if across else 'exact_duplicate_within_split',
                 items[0]['image'], detail=f'{kind}; {len(items)} occurrences. Potential leakage, not an accuracy estimate.')
            if len(signatures) > 1:
                flag('duplicate_image_annotations_differ', items[0]['image'], detail=f'{kind}; compare all labels; no automatic truth selection.')

    near_pairs, truncated, compared = [], False, 0
    if near_hamming is not None:
        candidates = [row for row in records if row['dhash64'] is not None]
        for index, first in enumerate(candidates):
            if truncated:
                break
            for second in candidates[index + 1:]:
                if first['sha256'] == second['sha256'] or (first['pixel_sha256'] and first['pixel_sha256'] == second['pixel_sha256']):
                    continue
                compared += 1
                distance = (first['dhash64'] ^ second['dhash64']).bit_count()
                if distance <= near_hamming:
                    near_pairs.append({'image_a': first['image'], 'split_a': first['split'], 'image_b': second['image'],
                                       'split_b': second['split'], 'hamming64': distance,
                                       'cross_split': first['split'] != second['split'], 'status': 'candidate_for_visual_review_only'})
                    if len(near_pairs) >= max_near_pairs:
                        truncated = True
                        break

    splits = {}
    for split in split_files:
        selected = [row for row in records if row['split'] == split]
        per_class = Counter()
        for row in selected:
            per_class.update(row['classes'])
        splits[split] = {'images': len(selected), 'labels_present': sum(row['label_state'] != 'missing_unknown' for row in selected),
                         'missing_labels_unknown': sum(row['label_state'] == 'missing_unknown' for row in selected),
                         'empty_labels_unreviewed': sum(row['label_state'] == 'empty_unreviewed' for row in selected),
                         'label_rows': sum(row['label_rows'] for row in selected),
                         'valid_box_rows_including_duplicates': sum(row['valid_boxes'] for row in selected),
                         'boxes_by_class': dict(per_class),
                         'declared_classes_absent': sorted(declared_classes - set(per_class)) if declared_classes else None}
    return {'schema_version': 1, 'audit_version': VERSION, 'created_at_utc': datetime.now(timezone.utc).isoformat(),
            'source': {'path': str(source.path), 'kind': 'zip_stream_no_extraction' if source.archive else 'local_filesystem',
                       'archive_sha256': file_sha256(source.path) if source.archive else None,
                       'yaml': source.yaml_name, 'yaml_sha256': hashlib.sha256(source.yaml_text.encode()).hexdigest() if source.yaml_text else None,
                       'config': source.config, 'actual_root': None if source.archive else str(source.root),
                       'archive_declared_absolute_path_not_followed': bool(source.archive and source.config.get('path'))},
            'options': {'pixel_hash': pixel_hash, 'near_hamming': near_hamming, 'max_near_pairs': max_near_pairs,
                        'normalized_corner_tolerance': tolerance},
            'class_names': class_names, 'nc': declared_nc, 'splits': splits,
            'totals': {'images': len(records), 'label_rows': sum(row['label_rows'] for row in records),
                       'valid_box_rows_including_duplicates': sum(row['valid_boxes'] for row in records),
                       'flags_by_code': dict(Counter(flag['code'] for flag in flags)),
                       'errors': sum(flag['severity'] == 'error' for flag in flags)},
            'duplicate_groups': duplicate_groups, 'near_duplicate_review': {'pairs': len(near_pairs),
                'cross_split_pairs': sum(pair['cross_split'] for pair in near_pairs), 'pairs_compared': compared,
                'truncated_at_limit': truncated, 'algorithm': '64-bit grayscale horizontal dHash, Hamming distance; no semantic equivalence asserted'},
            'limitations': ['Missing or empty labels are unknown/unreviewed, not confirmed negatives.',
                'Valid syntax does not establish complete/correct object classes, boxes, or equipment ownership.',
                'Perceptual similarity pairs require visual review; no leak/error assertion follows from dHash alone.',
                'No images, labels, weights, or split definitions are modified; no model, training, or accuracy evaluation is run.'],
            'records': records, 'flags': flags, 'near_pairs': near_pairs}


def save_audit(report, output):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    for key, filename in (('records', 'images.csv'), ('flags', 'flags.csv'), ('near_pairs', 'near_duplicate_review.csv')):
        rows = report[key]
        with (output / filename).open('x', newline='', encoding='utf-8-sig') as stream:
            fields = list(rows[0]) if rows else ['no_rows']
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for row in rows:
                writer.writerow({name: json.dumps(value, ensure_ascii=False, sort_keys=True) if isinstance(value, (dict, list)) else value
                                 for name, value in row.items()})
    with (output / 'report.json').open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path, help='Local YOLO data.yaml, dataset directory, or ZIP (read without extraction).')
    parser.add_argument('--output', required=True, type=Path, help='Fresh audit directory; existing paths are never overwritten.')
    parser.add_argument('--yaml-member', help='Explicit YAML member for a ZIP containing several datasets.')
    parser.add_argument('--root-override', type=Path, help='Actual relocated filesystem root; original YAML remains unchanged.')
    parser.add_argument('--names', nargs='+', help='Explicit class names for a root lacking data.yaml.')
    parser.add_argument('--nc', type=int)
    parser.add_argument('--pixel-hash', action='store_true', help='Decode one image at a time with Pillow; hash EXIF-normalized RGB+dimensions.')
    parser.add_argument('--near-hamming', type=int, choices=range(65), metavar='0..64', help='Optional perceptual review candidates; does not certify duplicates.')
    parser.add_argument('--max-near-pairs', type=int, default=1000)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Output already exists; choose a new folder.')
    if args.max_near_pairs <= 0:
        parser.error('--max-near-pairs must be positive.')
    source = Source(args.source, args.yaml_member, args.root_override)
    try:
        if source.root and args.output.resolve().is_relative_to(source.root):
            parser.error('Place audit output outside the source dataset to keep it read-only.')
        report = audit_dataset(source, names=args.names, nc=args.nc, pixel_hash=args.pixel_hash,
                               near_hamming=args.near_hamming, max_near_pairs=args.max_near_pairs)
        save_audit(report, args.output)
    finally:
        source.close()
    print(json.dumps({'output': str(args.output.resolve()), 'splits': report['splits'], 'totals': report['totals'],
                      'duplicate_groups': len(report['duplicate_groups']), 'near_duplicate_review': report['near_duplicate_review']}, indent=2))


if __name__ == '__main__':
    main()

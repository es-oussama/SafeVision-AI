"""Synthetic file/label regression tests; no detector or training imports."""
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('safevision_dataset_audit', ROOT / 'scripts/audit_detection_dataset.py')
AUDIT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(AUDIT)


class DetectionDatasetAuditTests(unittest.TestCase):
    def setUp(self):
        parent = ROOT / '.cache/tmp'
        parent.mkdir(parents=True, exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(prefix='dataset-audit-test-', dir=parent)
        self.root = Path(self.temporary.name)

    def tearDown(self):
        self.temporary.cleanup()

    def put(self, name, content):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content.encode() if isinstance(content, str) else content)

    def run_audit(self, **kwargs):
        source = AUDIT.Source(self.root)
        try:
            return AUDIT.audit_dataset(source, names=['Hardhat', 'Person', 'Safety Vest'], **kwargs)
        finally:
            source.close()

    def test_plain_yaml_handles_archive_style_names_and_inline_splits(self):
        parsed = AUDIT.parse_data_yaml('path: /content/PPE-Dataset\ntrain: [train/images, extra/images]\nval: valid/images\nnc: 3\nnames:\n- Hardhat\n- Person\n- Safety Vest\ndownload: echo must_not_execute\n')
        self.assertEqual(parsed['names'], ['Hardhat', 'Person', 'Safety Vest'])
        self.assertEqual(parsed['train'], ['train/images', 'extra/images'])
        self.assertNotIn('download', parsed)
        self.assertEqual(AUDIT.parse_data_yaml('names:\n  0: Hardhat\n  1: Person\n')['names'], {0: 'Hardhat', 1: 'Person'})

    def test_duplicate_yaml_keys_are_rejected(self):
        with self.assertRaises(ValueError):
            AUDIT.parse_data_yaml('train: train/images\ntrain: test/images\n')

    def test_invalid_labels_and_duplicates_are_separate_findings(self):
        self.put('train/images/a.jpg', b'file-hash-only-fixture')
        self.put('train/labels/a.txt', '0 .5 .5 .2 .2\n0 .5 .5 .2 .2\n3 .5 .5 .2 .2\n1 nan .5 .2 .2\n1 .02 .5 .2 .2\n2 .5 .5 0 .2\n2 .5 .5 .2\n')
        report = self.run_audit()
        found = report['totals']['flags_by_code']
        for code in ('duplicate_label_row', 'invalid_class_id', 'nonfinite_label_value', 'box_corners_outside_image',
                     'invalid_normalized_box', 'detection_label_column_count'):
            self.assertEqual(found[code], 1, code)
        self.assertEqual(report['splits']['train']['valid_box_rows_including_duplicates'], 2)

    def test_missing_and_empty_labels_never_become_confirmed_negatives(self):
        self.put('train/images/missing.jpg', b'missing')
        self.put('train/images/empty.jpg', b'empty')
        self.put('train/labels/empty.txt', '')
        report = self.run_audit()
        self.assertEqual(report['splits']['train']['missing_labels_unknown'], 1)
        self.assertEqual(report['splits']['train']['empty_labels_unreviewed'], 1)
        self.assertEqual({row['label_state'] for row in report['records']}, {'missing_unknown', 'empty_unreviewed'})

    def test_cross_split_same_bytes_and_conflicting_labels_are_reported(self):
        for split, label in [('train', '0 .5 .5 .2 .2'), ('test', '1 .5 .5 .2 .2')]:
            self.put(f'{split}/images/a.jpg', b'exact same image bytes')
            self.put(f'{split}/labels/a.txt', label)
        report = self.run_audit()
        group = report['duplicate_groups'][0]
        self.assertTrue(group['cross_split'])
        self.assertTrue(group['annotation_states_or_boxes_differ'])
        self.assertEqual(report['totals']['flags_by_code']['duplicate_image_annotations_differ'], 1)

    def test_zip_path_traversal_is_recorded_and_never_extracted(self):
        path = self.root / 'fixture.zip'
        with zipfile.ZipFile(path, 'w') as archive:
            archive.writestr('../outside.jpg', b'unsafe')
            archive.writestr('data.yaml', 'path: /content/old\ntrain: train/images\nnc: 1\nnames: [Person]\n')
            archive.writestr('train/images/a.jpg', b'image')
            archive.writestr('train/labels/a.txt', '0 .5 .5 .2 .2')
        source = AUDIT.Source(path)
        try:
            report = AUDIT.audit_dataset(source)
        finally:
            source.close()
        self.assertEqual(report['totals']['flags_by_code']['unsafe_archive_entry'], 1)
        self.assertEqual(report['totals']['images'], 1)
        self.assertFalse((self.root.parent / 'outside.jpg').exists())
        self.assertTrue(report['source']['archive_declared_absolute_path_not_followed'])

    def test_pixel_duplicates_detect_reencoded_images(self):
        from PIL import Image
        image = Image.new('RGB', (16, 16), (120, 60, 30))
        for split, compression in [('train', 0), ('val', 9)]:
            buffer = io.BytesIO()
            image.save(buffer, format='PNG', compress_level=compression)
            self.put(f'{split}/images/a.png', buffer.getvalue())
            self.put(f'{split}/labels/a.txt', '1 .5 .5 .4 .4')
        report = self.run_audit(pixel_hash=True)
        self.assertNotEqual(report['records'][0]['sha256'], report['records'][1]['sha256'])
        groups = [group for group in report['duplicate_groups'] if group['kind'] == 'identical_decoded_rgb']
        self.assertEqual(len(groups), 1)
        self.assertTrue(groups[0]['cross_split'])

    def test_perceptual_similarity_is_only_a_review_candidate(self):
        from PIL import Image
        for split, color in [('train', (120, 0, 0)), ('test', (0, 120, 0))]:
            buffer = io.BytesIO()
            Image.new('RGB', (16, 16), color).save(buffer, format='PNG')
            self.put(f'{split}/images/a.png', buffer.getvalue())
        report = self.run_audit(pixel_hash=True, near_hamming=0)
        self.assertEqual(len(report['duplicate_groups']), 0)
        self.assertEqual(report['near_pairs'][0]['status'], 'candidate_for_visual_review_only')
        self.assertTrue(report['near_pairs'][0]['cross_split'])

    def test_save_refuses_existing_output(self):
        report = self.run_audit()
        output = self.root / 'new-report'
        AUDIT.save_audit(report, output)
        self.assertTrue(json.loads((output / 'report.json').read_text())['audit_version'])
        with self.assertRaises(FileExistsError):
            AUDIT.save_audit(report, output)


if __name__ == '__main__':
    unittest.main()

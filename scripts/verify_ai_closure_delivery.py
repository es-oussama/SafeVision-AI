"""Verify the sealed AI reference, executed checks and final archive integrity."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sys
from urllib.parse import unquote
import xml.etree.ElementTree as ET
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.close_final_ai_validation import OUT, SOURCE, BASE, digest, read, save
from scripts import evaluate_final_models as evaluator

DELIVERY = ROOT / 'outputs/final-audit-20261220'
PACKAGE = DELIVERY / 'SafeVision-AI-V4-FINAL'


def evidence():
    before = read(OUT / 'preservation-before.json')
    assert digest(BASE) == before['base_sha256']
    assert digest(SOURCE / 'annotations-ai-draft.json') == before['original_reference_sha256']
    assert all(digest(SOURCE / 'images' / name) == sha for name, sha in before['images'].items())
    assert all(digest(ROOT / name) == sha for name, sha in before['models'].items())
    reference, items = evaluator.validate_reference(OUT / 'annotations-ai-corrected.json', True, OUT / 'reference-seal.json')
    try:
        evaluator.validate_reference(OUT / 'annotations-ai-corrected.json', False)
    except evaluator.core.AnnotationValidationError:
        pass
    else:
        raise AssertionError('AI reference passed the strict human gate')
    archive = read(OUT / 'independent28-controlled640/predictions.json')
    summary = read(OUT / 'independent28-controlled640/summary.json')
    published = read(ROOT / 'docs/final_model_validation.json')
    assert archive['reference_sha256'] == summary['reference_sha256'] == published['reference_sha256'] == digest(OUT / 'annotations-ai-corrected.json')
    assert len(archive['items']) == 224
    expected_forward = {'shape': [1, 3, 640, 640], 'device': 'cpu', 'dtype': 'torch.float32', 'threads': 4}
    assert all(row['actual_forward'] == expected_forward for row in archive['items'])
    assert len({(r['mode'], r['confidence'], r['image_id']) for r in archive['items']}) == 224
    assert all(r['support'] == 130 and r['ignored_gt'] == 9 for r in summary['global_metrics'])
    suites = list(ET.parse(OUT / 'qa-complete.xml').getroot().iter('testsuite'))
    qa = {k: sum(int(s.get(k, 0)) for s in suites) for k in ('tests', 'failures', 'errors', 'skipped')}
    assert qa == {'tests': 370, 'failures': 0, 'errors': 0, 'skipped': 0}
    browser = read(OUT / 'browser/browser-report.json')
    assert browser['passed'] and len([r for r in browser['observations'] if r['kind'] == 'page_render']) == 24
    assert browser['published_reference_sha256'] == published['reference_sha256']
    assert browser['ai_reference_counts_visible'] and browser['human_review_unchanged_drafts']
    package_check = read(OUT / 'packaged-app-check.json')
    assert package_check['passed'] and len(package_check['four_packaged_checkpoints_loaded']) == 4
    assert package_check['reference_sha256'] == published['reference_sha256']
    contract = read(OUT / 'annotation-contract-check.json')
    assert contract['draft_import_valid'] and contract['strict_human_gate_rejected']
    old_by_id = {i['image_id']: i for i in read(BASE)['items']}
    changes = []
    for item in items:
        old = {o['id']: o for o in old_by_id[item['image_id']]['objects']}
        new = {o['id']: o for o in item['objects']}
        for identifier in sorted(old.keys() | new.keys()):
            if old.get(identifier) != new.get(identifier):
                changes.append({'image_id': item['image_id'], 'object_id': identifier,
                                'before': old.get(identifier), 'after': new.get(identifier)})
    save(OUT / 'review/reference-object-diff.json', {'changes': changes, 'count': len(changes),
        'includes_uncertainty_note_updates': True, 'human_signatures_created': 0})
    result = {'verified_at': datetime.now(timezone.utc).isoformat(), 'passed': True,
        'reference_sha256': published['reference_sha256'], 'qualification': 'AI-assisted provisional, two passes of the same assistant',
        'images': 28, 'evaluated_objects': 130, 'ignored_regions': 9, 'actual_forwards': 224,
        'all_forward_conditions_verified': True, 'original_images_annotations_and_working_file_preserved': True,
        'all_original_model_weights_preserved': True, 'strict_human_gate_rejects_AI_reference': True,
        'annotation_tool_draft_import_passed': True, 'qa': qa, 'real_browser_page_combinations': 24,
        'image_export_formats_downloaded': browser['downloaded_files'], 'packaged_application_and_four_models_passed': True,
        'human_signatures_created': 0, 'independent_human_review_created': False,
        'physical_webcam': 'personal_execution_pending', 'training_performed': False,
        'model_sha256': before['models']}
    save(OUT / 'delivery-content-check.json', result)
    return result


def final():
    result = evidence()
    manifest = read(PACKAGE / 'MANIFEST_SHA256.json')
    for entry in manifest['files']:
        assert digest(PACKAGE / entry['file']) == entry['sha256'], entry['file']
    receipt = read(DELIVERY / 'delivery-receipt.json')
    archive_path = DELIVERY / 'SafeVision-AI-V4-FINAL.zip'
    assert digest(archive_path) == receipt['archive_sha256']
    with zipfile.ZipFile(archive_path) as archive:
        assert archive.testzip() is None
        for entry in manifest['files']:
            assert hashlib.sha256(archive.read(PACKAGE.name + '/' + entry['file'])).hexdigest() == entry['sha256']
    missing, checked = [], 0
    names = ['README.md', *['docs/' + name for name in ('TECHNICAL_REPORT.md', 'FINAL_AUDIT_CONCLUSION.md',
        'FINAL_TEST_REPORT.md', 'FINAL_DATASET_REPORT.md', 'FINAL_SOURCES_AND_LICENSES.md',
        'HUMAN_REVIEW_28_FR.md', 'WEBCAM_QUICK_TEST_FR.md', 'USER_GUIDE_FR.md', 'DEFENSE_DEMO_FR.md')]]
    for name in names:
        document = PACKAGE / name
        for raw in re.findall(r'\[[^\]]*\]\(([^)]+)\)', document.read_text(encoding='utf-8')):
            target = unquote(raw.strip('<>').split('#', 1)[0])
            if not target or re.match(r'^[A-Za-z]+://', target):
                continue
            checked += 1
            if not (document.parent / target).resolve().exists():
                missing.append({'file': name, 'target': target})
    assert not missing, missing
    for folder in ('src', 'scripts'):
        for source in (ROOT / folder).rglob('*.py'):
            assert digest(source) == digest(PACKAGE / source.relative_to(ROOT)), str(source)
    backup = DELIVERY / 'backups/SafeVision-AI-V4-FINAL-before-human-webcam-20261221.zip'
    assert digest(backup) == '97c43a9f9341fdbe5a013177e3010e686b1f74ce1ddabd6ab1efdc152dbdf772'
    result.update({'archive_sha256': receipt['archive_sha256'], 'archive_bytes': archive_path.stat().st_size,
        'manifest_payload_files_verified': len(manifest['files']), 'zip_crc_and_every_payload_sha256_verified': True,
        'packaged_current_source_matches_workspace': True, 'packaged_documentation_links_checked': checked,
        'missing_documentation_links': missing, 'previous_archive_backup_preserved': True})
    save(OUT / 'FINAL_VERIFICATION.json', result)
    print(json.dumps({'passed': True, 'files': len(manifest['files']), 'archive_bytes': result['archive_bytes'],
                      'archive_sha256': result['archive_sha256'], 'links_checked': checked}, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=['evidence', 'final'])
    args = parser.parse_args()
    if args.phase == 'evidence':
        print(json.dumps(evidence(), ensure_ascii=False))
    else:
        final()

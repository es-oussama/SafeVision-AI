"""Data preparation regressions; no neural network or training is invoked."""
import io
from pathlib import Path
import sys
import zipfile

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from stage_v4_dataset import parse_labels, remap_labels, safe_extract, split_groups


def test_mapping_uses_the_downloaded_12_class_release_and_keeps_coordinates():
    src = '0 0.500000 0.5 0.2 0.1\n5 0.4 0.5 0.3 0.8\n2 0.4 0.6 0.2 0.2\n'
    mapped, decisions = remap_labels(src)
    assert mapped == '0 0.500000 0.5 0.2 0.1\n1 0.4 0.5 0.3 0.8\n2 0.4 0.6 0.2 0.2\n'
    assert len(decisions) == 3
    assert all(d['reason'].endswith('pending_review') for d in decisions)


def test_missing_ppe_regions_do_not_become_positive_ppe_or_people():
    src = '\n'.join(f'{c} 0.5 0.5 0.2 0.2' for c in [1,3,4,6,7,8,9,10,11])
    mapped, decisions = remap_labels(src)
    assert mapped == ''
    assert len(decisions) == 9
    assert all(d['target_class_id'] is None and 'original_retained' in d['reason'] for d in decisions)


def test_subpixel_source_rounding_is_corrected_and_explained_in_derived_only():
    source='5 0.402330 0.574780 0.288170 0.850450\n'
    mapped, decisions=remap_labels(source)
    assert decisions[0]['original_row']==source.strip()
    assert decisions[0]['coordinate_action']=='clip_subpixel_decimal_rounding_to_visible_image'
    assert parse_labels(mapped,3)[0]['class_id']==1
    assert source=='5 0.402330 0.574780 0.288170 0.850450\n'
    with pytest.raises(ValueError):
        remap_labels('5 .4 .6 .2 .9')


@pytest.mark.parametrize('bad', ['0 nan .5 .2 .2', '0 .5 .5 0 .2', '0 .95 .5 .2 .2',
                                 '3 .5 .5 .2 .2', '1.0 .5 .5 .2 .2', '1 .5 .5 .2'])
def test_invalid_annotations_are_rejected_instead_of_silently_dropped(bad):
    with pytest.raises(ValueError):
        parse_labels(bad, 3)


def test_partition_keeps_whole_capture_groups_and_is_deterministic():
    rows = [{'source_group': f'g{i//2}'} for i in range(100)]
    assignments, target, actual = split_groups(rows)
    assert assignments == split_groups(rows)[0]
    assert target == {'train':70,'val':15,'test':15}
    assert sum(actual.values()) == 100
    assert all(abs(actual[s]-target[s])<=2 for s in target)
    assert len(assignments) == 50


def test_archive_traversal_is_refused(tmp_path):
    data=io.BytesIO()
    with zipfile.ZipFile(data,'w') as z:
        z.writestr('../outside.txt','do not extract')
    data.seek(0)
    with zipfile.ZipFile(data) as z, pytest.raises(ValueError):
        safe_extract(z,tmp_path/'contained')
    assert not (tmp_path/'outside.txt').exists()


def test_existing_destination_is_never_overwritten(tmp_path):
    destination=tmp_path/'existing';destination.mkdir()
    marker=destination/'keep.txt';marker.write_text('original')
    data=io.BytesIO()
    with zipfile.ZipFile(data,'w') as z:
        z.writestr('keep.txt','changed')
    data.seek(0)
    with zipfile.ZipFile(data) as z, pytest.raises(FileExistsError):
        safe_extract(z,destination)
    assert marker.read_text()=='original'

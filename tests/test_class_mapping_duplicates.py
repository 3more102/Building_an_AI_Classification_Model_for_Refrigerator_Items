"""Unified labels must map bijectively to classifier output indices."""
import json

import pytest

from src.data import prepare


@pytest.fixture
def make_preparator(tmp_path, monkeypatch):
    def factory(custom):
        cfg = {'data': {'dataset': {'custom_classes': [{'name': x} for x in custom]}},
               'paths': {'raw_data': tmp_path/'raw', 'processed_data': tmp_path/'processed',
                         'splits_dir': tmp_path/'splits', 'metadata_dir': tmp_path/'metadata'}}
        monkeypatch.setattr(prepare, 'load_config', cfg.__getitem__)
        return prepare.DataPreparator()
    return factory


@pytest.mark.parametrize('food,custom', [
    (['apple','apple'],['bottle']),
    (['apple'],['bottle','bottle']),
    (['apple','bottle'],['bottle']),
    (['apple','apple'],['apple','bottle','bottle']),
])
def test_duplicates_fail_without_overwriting_existing_mapping(make_preparator, food, custom):
    preparator = make_preparator(custom)
    path = preparator.metadata_dir/'class_mapping.json'
    sentinel = b'{"previous":true}\n'
    path.write_bytes(sentinel)
    with pytest.raises(ValueError, match='Duplicate class'):
        preparator.create_class_mapping({'classes': food})
    assert path.read_bytes() == sentinel


def test_duplicate_new_mapping_does_not_create_file(make_preparator):
    preparator = make_preparator(['apple'])
    with pytest.raises(ValueError, match='Duplicate class'):
        preparator.create_class_mapping({'classes': ['apple']})
    assert not (preparator.metadata_dir/'class_mapping.json').exists()


def test_unique_classes_preserve_order_and_bijection(make_preparator):
    preparator = make_preparator(['bottle','milk'])
    mapping = preparator.create_class_mapping({'classes':['zebra_fruit','apple']})
    names = ['zebra_fruit','apple','bottle','milk']
    assert mapping['classes'] == names
    assert mapping['num_classes'] == 4
    assert mapping['class_to_idx'] == {x:i for i,x in enumerate(names)}
    assert mapping['idx_to_class'] == {i:x for i,x in enumerate(names)}
    stored = json.loads((preparator.metadata_dir/'class_mapping.json').read_text())
    assert stored['class_to_idx'] == mapping['class_to_idx']
    assert stored['idx_to_class'] == {str(i):x for i,x in enumerate(names)}

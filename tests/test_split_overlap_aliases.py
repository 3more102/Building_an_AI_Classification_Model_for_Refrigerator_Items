"""Split integrity reports must agree on distinct aliased file paths."""
import pytest

from src.data.split import DataSplitter
from src.data.validate import DataValidator


@pytest.mark.parametrize(
    "train,val,test,expected",
    [
        (["apple/a.jpg"], ["apple\\a.jpg"], ["orange/b.jpg"], (1, 0, 0, 1)),
        (["./apple/a.jpg"], ["apple//a.jpg"], ["apple/a.jpg"], (1, 1, 1, 1)),
        (["apple/a.jpg", "orange/b.jpg"], ["apple/a.jpg"], ["orange/b.jpg"], (1, 1, 0, 2)),
        (["Apple/a.jpg"], ["apple/a.jpg"], ["apple/B.jpg"], (0, 0, 0, 0)),
        (["apple/a.jpg"], ["orange/a.jpg"], ["banana/a.jpg"], (0, 0, 0, 0)),
        (["apple/a.jpg"], ["apple/a.jpg"], ["apple/a.jpg"], (1, 1, 1, 1)),
    ],
)
def test_split_reports_agree(train, val, test, expected):
    keys = ("train_val_overlap", "train_test_overlap", "val_test_overlap", "total_overlap")
    # This operation is pure; avoid creating configured data directories.
    splitter = DataSplitter.__new__(DataSplitter)
    validator = DataValidator()
    from_splitter = splitter.validate_splits(train, val, test)
    from_validator = validator.check_split_integrity(train, val, test)

    assert tuple(from_splitter[k] for k in keys) == expected
    assert tuple(from_validator[k] for k in keys) == expected
    assert from_splitter["total"] == len(train) + len(val) + len(test)

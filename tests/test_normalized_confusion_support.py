"""Zero-support classes remain visible as finite zero rows in plots."""

from unittest.mock import patch
import warnings

import numpy as np
from PIL import Image
import pytest

from src.evaluation import plots


@pytest.mark.parametrize(
    "matrix",
    [
        [[2, 1, 0], [0, 0, 0], [1, 2, 1]],
        [[0, 0], [0, 0]],
        [[0, 0, 0], [1, 0, 1], [0, 0, 0]],
    ],
)
def test_normalized_heatmap_zero_support(tmp_path, matrix):
    cm = np.array(matrix)
    original = cm.copy()
    expected = np.array([
        [cell / sum(row) if sum(row) else 0.0 for cell in row]
        for row in matrix
    ])
    actual_heatmap = plots.sns.heatmap
    observed = []

    def inspect_heatmap(data, *args, **kwargs):
        np.testing.assert_allclose(data, expected)
        axes = actual_heatmap(data, *args, **kwargs)
        cells = axes.collections[0].get_array()
        assert not np.ma.getmaskarray(cells).any()
        observed.append(np.asarray(data).copy())
        return axes

    with warnings.catch_warnings(), patch.object(plots.sns, "heatmap", side_effect=inspect_heatmap):
        warnings.simplefilter("error", RuntimeWarning)
        plots.EvaluationPlots(tmp_path).plot_confusion_matrix(
            cm, [f"class{i}" for i in range(len(cm))], normalize=True
        )
    assert len(observed) == 1
    np.testing.assert_array_equal(cm, original)
    with Image.open(tmp_path / "confusion_matrix.png") as image:
        assert image.width > 0 and image.height > 0
        image.verify()


def test_normalized_supported_rows_and_raw_counts(tmp_path):
    cm = np.array([[2, 1], [1, 3]])
    real_heatmap = plots.sns.heatmap
    captured = []

    def inspect_heatmap(data, *args, **kwargs):
        captured.append(np.asarray(data).copy())
        return real_heatmap(data, *args, **kwargs)

    with patch.object(plots.sns, "heatmap", side_effect=inspect_heatmap):
        plotter = plots.EvaluationPlots(tmp_path)
        plotter.plot_confusion_matrix(cm, ["one", "two"], normalize=True)
        plotter.plot_confusion_matrix(cm, ["one", "two"], filename="raw.png")
    np.testing.assert_allclose(captured[0], [[2/3, 1/3], [1/4, 3/4]])
    np.testing.assert_array_equal(captured[1], cm)
    with Image.open(tmp_path / "raw.png") as image:
        image.verify()

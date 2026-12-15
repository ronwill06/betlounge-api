from math import nextafter

import pytest

from app.probability_metrics import CalibrationBin, calibration_bins


@pytest.mark.parametrize("index", range(1, 10))
def test_calibration_bins_use_exact_decile_boundaries(index):
    boundary = index / 10
    below = nextafter(boundary, 0.0)

    bins = calibration_bins(iter([(below, 0), (boundary, 1)]))

    assert bins[index - 1] == CalibrationBin((index - 1) / 10, boundary, 1, below, 0.0)
    assert bins[index] == CalibrationBin(boundary, (index + 1) / 10, 1, boundary, 1.0)
    assert sum(bin_.count for bin_ in bins) == 2


def test_calibration_bins_include_endpoints_and_keep_empty_bins():
    bins = calibration_bins([(0.0, 0), (0.9, 0), (1.0, 1)])

    assert len(bins) == 10
    assert bins[0] == CalibrationBin(0.0, 0.1, 1, 0.0, 0.0)
    assert all(bin_.count == 0 for bin_ in bins[1:-1])
    assert bins[1] == CalibrationBin(0.1, 0.2, 0, None, None)
    assert bins[-1] == CalibrationBin(0.9, 1.0, 2, 0.95, 0.5)


@pytest.mark.parametrize("forecast", [(-0.01, 0), (1.01, 1), (float("nan"), 0), (float("inf"), 1), (0.5, 2)])
def test_calibration_bins_reject_invalid_forecasts(forecast):
    with pytest.raises(ValueError, match="invalid evaluation data"):
        calibration_bins([forecast])

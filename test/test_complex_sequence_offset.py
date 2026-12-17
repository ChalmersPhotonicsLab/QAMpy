import numpy as np
import pytest

from qampy.core.ber_functions import DataSyncError, find_sequence_offset_complex


def test_complex_offset_matches_rotation_score():
    tx = np.array([-1+1j, 1+1j, 1+1j, -1+1j, 1-1j, -1+1j, -1-1j, 1+1j])
    rx = np.array([1+1j, -1+1j, -1-1j, 1+1j, -1+1j, 1-1j, -1+1j, -1-1j])

    lag, rotated, phase, score = find_sequence_offset_complex(tx, rx)

    # Use direct correlation instead of the FFT-backed production path.
    expected = max(np.correlate(tx, rx * 1j**i, mode="full").real.max() for i in range(4))
    np.testing.assert_array_equal(rotated, rx * 1j**phase)
    np.testing.assert_allclose(np.correlate(tx, rotated, mode="full").real[lag + len(rx) - 1], expected)
    assert score == pytest.approx(expected)


@pytest.mark.parametrize("fill", [0, np.nan])
def test_complex_offset_without_positive_finite_peak_raises_sync_error(fill):
    tx = np.array([1+1j, -1+1j, -1-1j, 1-1j])
    rx = np.full_like(tx, fill)
    with pytest.raises(DataSyncError, match="No positive finite correlation peak"):
        find_sequence_offset_complex(tx, rx)


@pytest.mark.parametrize("phase", range(4))
def test_complex_offset_recovers_shift_and_quadrant(phase):
    rng = np.random.default_rng(133)
    tx = rng.choice([1+1j, 1-1j, -1+1j, -1-1j], size=57)
    rx = np.pad(tx * 1j**phase, (4, 8))

    lag, rotated, chosen, score = find_sequence_offset_complex(tx, rx)

    assert lag == -4
    assert chosen == (-phase) % 4
    assert score == pytest.approx(114)
    np.testing.assert_array_equal(rotated[4:61], tx)


def test_real_offset_preserves_full_correlation():
    tx = np.array([1., -2., 3., 4.])
    rx = np.pad(tx, (1, 2))
    lag, rotated, phase, score = find_sequence_offset_complex(tx, rx)
    assert lag == -1
    assert phase == 0
    np.testing.assert_array_equal(rotated, rx)
    np.testing.assert_allclose(score, np.correlate(tx, rx, mode="full"), atol=1e-13)

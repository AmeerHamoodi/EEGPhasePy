import numpy as np
import pytest

from EEGPhasePy.spatial import (
    HJORTH_NEIGHBORS,
    apply_spatial_filter,
    hjorth_laplacian,
    hjorth_weights,
    nearest_neighbors,
)

CH_NAMES = ['FC5', 'FC1', 'C3', 'CP5', 'CP1', 'Cz']


def test_hjorth_laplacian_by_name_uses_default_neighbours():
    rng = np.random.default_rng(0)
    data = rng.normal(size=(len(CH_NAMES), 100))

    result = hjorth_laplacian(data, 'C3', ch_names=CH_NAMES)

    neighbours = [CH_NAMES.index(name) for name in HJORTH_NEIGHBORS['C3']]
    np.testing.assert_allclose(
        result, data[2] - data[neighbours].mean(axis=0))


def test_hjorth_by_index_matches_by_name():
    data = np.arange(600, dtype=float).reshape(6, 100) ** 1.5
    by_name = hjorth_laplacian(data, 'C3', ['FC1', 'CP1'], CH_NAMES)
    by_index = hjorth_laplacian(data, 2, [1, 4])
    np.testing.assert_allclose(by_name, by_index)


def test_hjorth_weights_sum_to_zero():
    weights = hjorth_weights(6, 'C3', ch_names=CH_NAMES)
    assert weights.sum() == pytest.approx(0)
    assert weights[2] == 1


@pytest.mark.parametrize('kwargs, error, message', [
    ({'center': 'C3'}, ValueError, 'ch_names must be given'),
    ({'center': 'Pz', 'ch_names': CH_NAMES}, ValueError, 'no default'),
    ({'center': 2, 'neighbors': [2, 3]}, ValueError, 'cannot also be'),
    ({'center': 2, 'neighbors': [9]}, ValueError, 'out of range'),
    ({'center': 2, 'neighbors': [1, 1]}, ValueError, 'duplicates'),
    ({'center': 2.0, 'neighbors': [1]}, TypeError, 'int indices'),
])
def test_hjorth_weights_validation(kwargs, error, message):
    with pytest.raises(error, match=message):
        hjorth_weights(6, **kwargs)


def test_apply_spatial_filter_checks_shapes():
    with pytest.raises(ValueError, match='weights has 2 values for 3'):
        apply_spatial_filter(np.ones((3, 10)), [1, -1])
    with pytest.raises(ValueError, match='data must be a 2D array'):
        apply_spatial_filter(np.ones(10), [1])


def test_nearest_neighbors_sorted_and_skips_same_position():
    positions = [[0, 0, 0], [3, 0, 0], [0, 1, 0], [0, 0, 2], [0, 0, 0],
                 [0, 0, 5]]
    np.testing.assert_array_equal(nearest_neighbors(positions, 0, 3),
                                  [2, 3, 1])
    # the result does not depend on the unit of the positions
    np.testing.assert_array_equal(
        nearest_neighbors(np.array(positions) * 1e-3, 0, 3), [2, 3, 1])
    np.testing.assert_array_equal(
        nearest_neighbors(np.array(positions)[:, :2], 0, 2), [2, 1])


@pytest.mark.parametrize('args, error, message', [
    ((np.zeros((3, 3)), 0), ValueError, 'only 0 channels'),
    ((np.eye(3), 0, 4), ValueError, 'only 2 channels'),
    ((np.eye(3), 5, 1), ValueError, 'out of range'),
    ((np.eye(3), 'C3', 1), TypeError, 'center must be an int'),
    ((np.eye(4), 0, 1), ValueError, '2 or 3 columns'),
    (([[0, 0, np.nan]], 0, 1), ValueError, 'finite'),
])
def test_nearest_neighbors_validation(args, error, message):
    with pytest.raises(error, match=message):
        nearest_neighbors(*args)

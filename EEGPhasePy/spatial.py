'''
Spatial filters that turn multichannel EEG into the single channel every
estimator takes.

Phase-triggered stimulation usually targets a spatially filtered signal
rather than one electrode. For the motor-cortex mu rhythm, for example,
:cite:t:`Zrenner2018-hh` used a Hjorth (surface Laplacian) montage centred on
C3: C3 minus the mean of FC1, FC5, CP1 and CP5. Apply the same spatial filter
to the training data, to every real-time window and to the recording the
triggers are analysed on.
'''
from typing import Optional, Sequence, Union

import numpy as np
import numpy.typing as npt

from .utils.check import _check_int, _check_real_array

#: Nearest-neighbour Hjorth montages commonly used for phase-triggered TMS
#: of the motor cortex :cite:p:`Zrenner2018-hh`
HJORTH_NEIGHBORS = {
    'C3': ('FC1', 'FC5', 'CP1', 'CP5'),
    'C4': ('FC2', 'FC6', 'CP2', 'CP6'),
}

Channel = Union[int, str]


def _channel_index(channel: Channel, n_channels: int,
                   ch_names: Optional[Sequence[str]]) -> int:
    if isinstance(channel, str):
        if ch_names is None:
            raise ValueError(
                f'channel {channel!r} is a name, so ch_names must be given')
        if channel not in ch_names:
            raise ValueError(f'channel {channel!r} is not in ch_names')
        return list(ch_names).index(channel)
    if isinstance(channel, (bool, np.bool_)) or \
            not isinstance(channel, (int, np.integer)):
        raise TypeError('channels must be given as int indices or str names')
    if not 0 <= channel < n_channels:
        raise ValueError(
            f'channel index {channel} is out of range for {n_channels} '
            'channels')
    return int(channel)


def nearest_neighbors(positions: npt.ArrayLike, center: int,
                      n_neighbors: int = 4) -> np.ndarray:
    '''
    Indices of the channels closest to ``center``.

    Use it to build a Hjorth montage around a channel that has no entry in
    :data:`HJORTH_NEIGHBORS`, by passing the result to
    :func:`hjorth_weights` or :func:`hjorth_laplacian` as ``neighbors``.

    Parameters
    ----------
    positions : array_like (n_channels, 2) | array_like (n_channels, 3)
        Electrode positions, in any unit. Prefer 3D positions: 2D layouts
        distort distances near the edge of the cap
    center : int
        Index of the centre channel
    n_neighbors : int
        Number of neighbours to return

    Returns
    -------
    neighbors : array (n_neighbors,)
        Channel indices, closest first. Channels at the same position as
        ``center`` (some montages list one electrode under two names, such
        as T3 and T7) are skipped
    '''
    positions = _check_real_array(positions, 'positions',
                                  contents='coordinates',
                                  ndim=(2,)).astype(float, copy=False)
    if positions.shape[1] not in (2, 3):
        raise ValueError(
            'positions must have 2 or 3 columns, got '
            f'{positions.shape[1]}')
    center = _channel_index(_check_int(center, 'center'), len(positions),
                            None)
    n_neighbors = _check_int(n_neighbors, 'n_neighbors', minimum=1)

    distances = np.linalg.norm(positions - positions[center], axis=1)
    # "the same position" allows for rounding, whatever the unit
    candidates = np.flatnonzero(distances > 1e-6 * distances.max())
    if len(candidates) < n_neighbors:
        raise ValueError(
            f'only {len(candidates)} channels have a different position '
            f'from the centre channel, but n_neighbors is {n_neighbors}')
    order = np.argsort(distances[candidates], kind='stable')
    return candidates[order[:n_neighbors]]


def hjorth_weights(n_channels: int,
                   center: Channel,
                   neighbors: Optional[Sequence[Channel]] = None,
                   ch_names: Optional[Sequence[str]] = None) -> np.ndarray:
    '''
    Spatial filter weights of a Hjorth (nearest-neighbour Laplacian)
    montage: +1 for the centre channel and -1 / n for each of its n
    neighbours

    Parameters
    ----------
    n_channels : int
        Number of channels in the data the weights will be applied to
    center : int | str
        Index or name of the centre channel
    neighbors : sequence of int | str | None
        Indices or names of the surrounding channels. If None, ``center``
        must be a name in :data:`HJORTH_NEIGHBORS`
    ch_names : sequence of str | None
        Channel names, in data order. Required when channels are given by
        name, e.g. ``raw.ch_names`` in MNE

    Returns
    -------
    weights : array (n_channels,)
        Weights for :func:`apply_spatial_filter`
    '''
    if ch_names is not None and len(ch_names) != n_channels:
        raise ValueError(
            f'ch_names has {len(ch_names)} names for {n_channels} channels')
    if neighbors is None:
        if center not in HJORTH_NEIGHBORS:
            raise ValueError(
                f'no default neighbours for {center!r}; pass neighbors '
                f'explicitly (defaults exist for {tuple(HJORTH_NEIGHBORS)})')
        neighbors = HJORTH_NEIGHBORS[center]
    if len(neighbors) == 0:
        raise ValueError('neighbors must contain at least one channel')

    center_index = _channel_index(center, n_channels, ch_names)
    neighbor_indices = [_channel_index(channel, n_channels, ch_names)
                        for channel in neighbors]
    if center_index in neighbor_indices:
        raise ValueError('the centre channel cannot also be a neighbour')
    if len(set(neighbor_indices)) != len(neighbor_indices):
        raise ValueError('neighbors must not contain duplicates')

    weights = np.zeros(n_channels)
    weights[center_index] = 1.0
    weights[neighbor_indices] = -1.0 / len(neighbor_indices)
    return weights


def apply_spatial_filter(data: npt.ArrayLike,
                         weights: npt.ArrayLike) -> np.ndarray:
    '''
    Combine channels into one signal with a weighted sum

    Parameters
    ----------
    data : array_like (n_channels, n_samples)
        Multichannel EEG
    weights : array_like (n_channels,)
        Weight of each channel, e.g. from :func:`hjorth_weights`

    Returns
    -------
    signal : array (n_samples,)
        The spatially filtered signal
    '''
    data = _check_real_array(data, 'data', contents='samples', ndim=(2,))
    weights = _check_real_array(weights, 'weights', ndim=(1,))
    if len(weights) != data.shape[0]:
        raise ValueError(
            f'weights has {len(weights)} values for {data.shape[0]} '
            'channels')
    return weights @ data


def hjorth_laplacian(data: npt.ArrayLike,
                     center: Channel,
                     neighbors: Optional[Sequence[Channel]] = None,
                     ch_names: Optional[Sequence[str]] = None) -> np.ndarray:
    '''
    Hjorth (nearest-neighbour Laplacian) spatial filter: the centre channel
    minus the mean of its neighbours

    Parameters
    ----------
    data : array_like (n_channels, n_samples)
        Multichannel EEG
    center : int | str
        Index or name of the centre channel
    neighbors : sequence of int | str | None
        Indices or names of the surrounding channels. If None, ``center``
        must be a name in :data:`HJORTH_NEIGHBORS`, e.g. ``'C3'``
    ch_names : sequence of str | None
        Channel names, in data order. Required when channels are given by
        name

    Returns
    -------
    signal : array (n_samples,)
        The spatially filtered signal

    Examples
    --------
    With an MNE recording:

    >>> c3_hjorth = hjorth_laplacian(raw.get_data(), 'C3',
    ...                              ch_names=raw.ch_names)  # doctest: +SKIP
    '''
    data = _check_real_array(data, 'data', contents='samples', ndim=(2,))
    weights = hjorth_weights(data.shape[0], center, neighbors, ch_names)
    return apply_spatial_filter(data, weights)

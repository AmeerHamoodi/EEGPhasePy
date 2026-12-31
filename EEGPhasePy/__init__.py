'''
EEGPhasePy: a toolkit for real-time and pseudo-real-time EEG phase
estimation
'''
from importlib.metadata import PackageNotFoundError, version

from . import (
    estimators,
    ground_truth,
    offline,
    simulation,
    spatial,
    stats,
    utils,
    viz,
)

try:
    __version__ = version('eegphasepy')
except PackageNotFoundError:  # running from a source checkout
    __version__ = '0+unknown'

__all__ = ['estimators', 'ground_truth', 'offline', 'simulation', 'spatial',
           'stats', 'utils', 'viz', '__version__']

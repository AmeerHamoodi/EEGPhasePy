API Reference
===================

Here you can find the API reference for EEGPhasePy.

.. _api-estimators:

Estimators
----------------
The methods shared by every estimator (phase statistics, plots and parameters) are documented once, on
:class:`~EEGPhasePy.estimators.Estimator`. Each estimator below lists only what it adds or overrides.

.. autoclass:: EEGPhasePy.estimators.Estimator
    :members:

.. autoclass:: EEGPhasePy.estimators.ETP
    :members:
    :show-inheritance:

.. autoclass:: EEGPhasePy.estimators.PHASTIMATE
    :members:
    :show-inheritance:

.. autoclass:: EEGPhasePy.estimators.EPN
    :members:
    :show-inheritance:

.. autoclass:: EEGPhasePy.estimators.PredictionResult
    :members:


Simulation
------------------
.. automodule:: EEGPhasePy.simulation
    :members:


Offline analysis
------------------
.. automodule:: EEGPhasePy.offline
    :members: add_phase_metadata, PhaseMetadataResult


Circular statistics
--------------------
.. automodule:: EEGPhasePy.stats
    :members:


Spatial filters
------------------
.. automodule:: EEGPhasePy.spatial
    :members:


Ground truth
------------------
.. automodule:: EEGPhasePy.ground_truth
    :members:
    :special-members: __call__


Visualization
------------------
.. automodule:: EEGPhasePy.viz
    :members:


Timing
------------------
.. automodule:: EEGPhasePy.utils.timing
    :members:
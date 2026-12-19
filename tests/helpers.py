from EEGPhasePy.estimators import Estimator


class StubEstimator(Estimator):
    '''
    Minimal concrete estimator for testing the shared Estimator methods,
    since Estimator itself is abstract
    '''

    def fit(self, training_data, *args, **kwargs):
        return self

    def estimate_phase(self, data):
        return 0.0

    def predict(self, data, target_phase, tolerance=5):
        target_phase, tolerance = self._check_prediction_args(
            target_phase, tolerance)
        return self._prediction(self.estimate_phase(data), target_phase,
                                tolerance)

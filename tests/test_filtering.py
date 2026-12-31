import numpy as np
import pytest
import scipy.signal as signal

from EEGPhasePy.utils.filtering import _filtfilt

FIR = signal.firwin(51, [8, 13], fs=250, pass_zero=False)
BA = np.array(signal.butter(2, [8, 13], btype='bandpass', fs=250))
SOS = signal.butter(2, [8, 13], btype='bandpass', fs=250, output='sos')


@pytest.mark.parametrize('dsp_filter, reference', [
    (FIR, lambda x, **kw: signal.filtfilt(FIR, 1.0, x, **kw)),
    (BA, lambda x, **kw: signal.filtfilt(BA[0], BA[1], x, **kw)),
    (SOS, lambda x, **kw: signal.sosfiltfilt(SOS, x, **kw)),
])
def test_filtfilt_padlen(dsp_filter, reference):
    data = np.random.default_rng(0).normal(size=(3, 400))
    np.testing.assert_array_equal(_filtfilt(dsp_filter, data),
                                  reference(data))
    np.testing.assert_array_equal(_filtfilt(dsp_filter, data, padlen=7),
                                  reference(data, padlen=7))


def test_filtfilt_padlen_allows_short_data():
    data = np.random.default_rng(0).normal(size=100)
    with pytest.raises(ValueError, match='padlen'):
        _filtfilt(FIR, data)
    assert _filtfilt(FIR, data, padlen=99).shape == data.shape

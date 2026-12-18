'''
Regenerate the resting-state excerpt used by the gallery examples.

The examples use channel O1 of the eyes-closed resting-state recording of
sub-001 in OpenNeuro ds004504 (CC0; Miltiadous et al., 2023,
doi:10.3390/data8060095). Committing this one channel (~1 MB) means building
the docs does not depend on OpenNeuro being reachable.

Run from the repository root:

    pip install openneuro-py mne
    python docs/tools/make_example_data.py
'''
from pathlib import Path
import tempfile

import mne
import numpy as np
import openneuro

DATASET = 'ds004504'
TAG = '1.0.8'
SUBJECT = 'sub-001'
CHANNEL = 'O1'
OUTPUT = Path(__file__).parents[1] / 'examples' / \
    f'{DATASET}_{SUBJECT}_{CHANNEL}.npz'

with tempfile.TemporaryDirectory() as directory:
    openneuro.download(dataset=DATASET, tag=TAG, target_dir=directory,
                       include=[SUBJECT])
    raw = mne.io.read_raw_eeglab(
        Path(directory) / SUBJECT / 'eeg' /
        f'{SUBJECT}_task-eyesclosed_eeg.set', preload=True, verbose=False)

np.savez_compressed(
    OUTPUT,
    data=raw.get_data(picks=[CHANNEL])[0].astype(np.float32),  # volts
    sfreq=raw.info['sfreq'],
    channel=CHANNEL,
    source=f'OpenNeuro {DATASET} {TAG}, {SUBJECT} eyes-closed, CC0',
)
print(f'Wrote {OUTPUT}')

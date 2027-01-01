---
title: "EEGPhasePy: A toolbox for real-time EEG phase estimation"
tags:
  - Python
  - electroencephalography
  - EEG-TMS
authors:
  - name: Ameer Hamoodi
    orcid: 0009-0006-4375-8104
    corresponding: true
    affiliation: "1, 2"
  - name: Christian Brodbeck
    orcid: 0000-0001-8380-639X
    affiliation: 1
  - name: Ammar Ali
    affiliation: 1
  - name: Mustaali Hussain
    orcid: 0009-0004-7096-2763
    affiliation: 3
  - name: Aimee Nelson
    orcid: 0000-0003-1279-0815
    affiliation: "1, 3"
affiliations:
  - name: School of Biomedical Engineering, McMaster University, Hamilton, ON, Canada
    index: 1
  - name: Department of Medicine, McMaster University, Hamilton, ON, Canada
    index: 2
  - name: Department of Kinesiology, McMaster University, Hamilton, ON, Canada
    index: 3
date: 9 July 2026
bibliography: paper.bib
---

# Summary

Electroencephalography (EEG) measures synchronized electrical activity of the brain. Transcranial magnetic stimulation (TMS), a form of non-invasive brain stimulation, triggered at specific EEG phases has risen in popularity for both understanding basic neurophysiology and as a novel potential therapeutic avenue for various neurological and psychiatric illnesses [@ZRENNER2024545]. However, targeting specific EEG phases for TMS delivery is technically challenging, limiting its usability [@McIntosh_2020].
`EEGPhasePy` is an open-source toolbox for both real-time implementation of EEG phase estimation algorithms and offline analysis. It currently includes Educated Temporal Prediction (ETP) [@Shirinpour2020], PHASTIMATE [@Zrenner2020-zb] and the EEG Phase Prediction Network (EPN) [@Liu2025]. We have included comprehensive documentation alongside multiple tutorials and a practical walkthrough of EEG phase estimation in real-time.

# Statement of need

Closed-loop non-invasive neurostimulation has risen in popularity as a potential therapeutic avenue for many neurological conditions including depression, Alzheimer's disease and chronic pain [@ZRENNER2024545]. The phase of ongoing EEG is a closed-loop target that holds potential for understanding basic neurophysiology and enhancing clinical intervention. Delivering TMS at specific phases in alpha and theta appears to result in higher/lower corticospinal and cortical excitability [@Zrenner2018-hh; @Gordon2022; @Wischnewski2022] and can influence motor learning [@Hussain2021]. However, not all studies have found an effect of phase [@Madsen2019], highlighting the need for accessible tools to conduct and replicate these experiments. A small number of studies have been conducted to test the clinical potential of repetitive TMS (rTMS) triggered at specific EEG phases in depression and post-stroke rehabilitation [@George2023; @Wala2024]. Both trials reported clinical improvement, but no significant difference between phase-triggered rTMS and the control stimulation. Larger trials are registered in stroke [@NCT05600374] and depression [@NCT07862205]. A major challenge for neurophysiologists wanting to apply phase-triggered rTMS to their work is the technical difficulty of accurately delivering rTMS at specific phases and measuring the accuracy of their approaches. This was an issue for our lab when first attempting to conduct phase-triggered TMS experiments and ultimately led to the development of this library.

`EEGPhasePy` was developed to be used by neurophysiologists to conduct phase-triggered TMS experiments. The package's documentation was shaped by questions colleagues unfamiliar with but interested in phase estimation asked. It contains guides for overcoming common technical challenges such as jitter in TMS trigger timing, EEG packet delay and EEG packet send rate variations across systems. As well, it contains methods for performing large-scale offline analyses of open-loop TMS-EEG or TMS-EMG studies to identify phase-cortical/corticospinal excitability relationships.

# State of the field

At present, the field consists of open-source implementations of particular phase estimation algorithms and platforms for running closed-loop experiments. For algorithms, code for ETP was shared alongside its publication [@Shirinpour2020]. Additionally, the `PHASTIMATE` package was released by Zrenner et al. in 2020 [@Zrenner2020-zb] but only implements autoregressive (AR) phase estimation and genetic optimization for AR phase estimation parameters in MATLAB. It also does not include a licence or contribution guidelines, making it difficult to build on.

For platforms, the BEST toolbox is a MATLAB toolbox for designing and running brain stimulation studies, including closed-loop protocols [@Hassan2022]. `NeuroSimo` runs closed-loop EEG-TMS protocols written in Python and has been used to deliver TMS with `PHASTIMATE` at a median timing error of 0.2 ms, but it requires a real-time Linux system and supports two EEG amplifier models [@Kahilakoski2025]. These platforms focus on running the experiment, whereas `EEGPhasePy` focuses on the phase estimation itself. It provides multiple algorithms that are used in the same way, alongside methods for simulating an experiment and measuring accuracy. As `EEGPhasePy` works on arrays of EEG data, it is not tied to a specific amplifier and can be used on Windows, macOS and Linux.

**Build vs contribute:** We opted to develop a new library rather than contribute to MNE-Python because MNE was not designed for use in real-time applications. The `Raw` class is not amenable to sliding window creation, which is necessary for real-time
EEG processing. The MNE-Python real-time package was discontinued in favor of MNE-LSL and MNE-LSL relies on Lab Streaming Layer (LSL) for communication. However, multiple EEG amplifiers, including the amplifiers in our lab, do not use LSL for streaming data. By creating a separate library, we ensure phase estimation can be used across labs.

# Software design

`EEGPhasePy` was designed with two goals in mind: 1) ensure the package is easily used by neurophysiologists without significant coding experience and 2) ensure new algorithms and metrics can easily be added to the package. The first goal was accomplished by including non-software related documentation such as our phase estimation guide and guide for real-time phase estimation. These guides arose from discussions with non-engineering colleagues. Additionally, we followed an `sklearn`-like architecture for designing phase estimation algorithms. Each phase estimation algorithm is a child of a parent `Estimator` containing a `fit`, `predict` and various metric/visualization methods. The goal of our architecture is to make using an estimation algorithm intuitive so that after learning to implement one algorithm, the user could theoretically easily implement other algorithms.

For goal 2, we designed a general `Estimator` class that contains both a `fit` and `predict` method. This approach makes it easy to train the phase estimator on resting-state EEG and then use it on new recordings by pickling the trained model. Further, the `Estimator` class contains common metrics and visualizations that allow scientists to test the accuracy of their phase estimation algorithm. As new metrics become adopted by the literature, they can be easily added to the `EEGPhasePy` library and become widely accessible as a result of the `Estimator` class. As any child of `Estimator` can be passed to our `simulate` function, scientists can also replay a recording through an algorithm as if it arrived in real-time, accounting for the packet size and latency of their own system, before collecting data from participants. We implemented automated tests for each phase estimation algorithm on synthetic EEG data, which ensures the algorithm is performing with expected accuracy for that model. Additionally, we created GitHub Actions to automatically test for linting errors using `flake8`, run the tests using `pytest` and build the docs, which are hosted on `readthedocs`. Our GitHub Actions run these tests across multiple Python versions on Windows, macOS and Linux for compatibility.

# Research impact statement

We have utilized `EEGPhasePy` to benchmark alpha and theta phase estimation in people living with dementia, using an open dataset of resting-state EEG from 88 older adults, including people with Alzheimer's disease and frontotemporal dementia [@Hamoodi2026]. This is important for both phase-triggered TMS and offline phase analyses in this population, as dementia can alter the stability of EEG rhythms. `EEGPhasePy` is also part of the offline analysis for our ongoing proof-of-concept study of state-dependent TMS, delivered during working memory maintenance, in people living with dementia [@NCT07673770], where it will be used to relate pre-pulse EEG phase to TMS-evoked potentials.

While `EEGPhasePy` is still in its early stages, multiple labs have indicated interest in performing phase-triggered TMS experiments in both clinical and non-clinical populations, but have been unable to do so due to the technical challenge of performing EEG phase estimation. To support these labs, `EEGPhasePy` can be installed through PyPI and its documentation includes guides and runnable examples on both simulated and open EEG data. Further, due to the extensibility of our package, new algorithms, metrics and visualization modes can be easily integrated.

# AI usage disclosure

Generative AI was used as an additional code reviewer (Claude Code and GitHub Copilot) and did not replace human review of the code or human testing of the code. Generative AI made contributions to code development as well as documentation (Claude Code). Claude Opus 5.6 (through Claude Code) was also used in the preparation of this paper.
All documentation, code and paper text was reviewed thoroughly by the authors. The authors made the core design decisions and take fully responsibility for the contents of the code and paper.

# Acknowledgements

AH gratefully acknowledges the contributions of the Alzheimer Society Research Program, made possible by the Alzheimer Society of Canada. Their support was essential in making this research possible.

# References

# Contributing to EEGPhasePy

## Getting started

Fork the repository on GitHub and clone your fork, branching off the latest `master`.

```bash
git clone https://github.com/<your-username>/EEGPhasePy.git
cd EEGPhasePy
git checkout master
git checkout -b my-feature
```

## Setting up your environment

Create and activate a Python virtual environment, then install the package in editable mode with the test dependencies:

```bash
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
pip install -e ".[test]"
```

To also work on the documentation, install the pinned docs dependencies:

```bash
pip install -r docs/requirements.txt -e .
```

## Running the tests

```bash
flake8 EEGPhasePy
pytest
```

Tests that use real EEG (the `resting_state_eeg` fixture) download one recording from OpenNeuro on first use and are skipped on GitHub Actions.

## Building the documentation

CI builds the documentation and runs every gallery example; a failing example fails the build. Before opening a pull request, build it locally with warnings treated as errors and fix any warnings your change adds. A warning that an intersphinx inventory could not be fetched is a network problem and can be ignored:

```bash
python -m sphinx -W --keep-going -b html docs/source docs/build/html
```

The built HTML will be at `docs/build/html/index.html`.

## Adding an estimator

See [Adding an estimator](https://eegphasepy.readthedocs.io/en/latest/usage/adding_estimator.html) for the base class contract, the validation helpers, and the tests and documentation a new estimator needs.

## Submitting a pull request

1. Make your changes on your feature branch.
2. Add or update tests to cover your changes.
3. Add or update the relevant documentation.
4. Open a pull request against `master` on the main repository.

## Releasing

1. Update `version` in `pyproject.toml` and `CITATION.cff`.
2. Merge to `master`, then tag the merge commit and push the tag:

   ```bash
   git tag v0.1.0
   git push origin v0.1.0
   ```

The release workflow checks that the tag matches the package version, builds the sdist and wheel, publishes them to PyPI and creates a GitHub release. With the Zenodo–GitHub integration enabled, the release is archived with its own DOI.

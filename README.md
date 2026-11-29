# VoluShield

A research codebase exploring encryption and decryption workflows for 3D MRI volumes. The implementation combines chaotic sequence generation, volume permutation/diffusion, cryptographic helpers, and image-quality/performance measurements.

## Project areas

- `src/chaos/` — hyperchaotic system and sequence generation
- `src/encryption/` and `src/decryption/` — volume transformation pipelines
- `src/crypto/` — signature, hash, and seed-derivation helpers
- `src/preprocessing/` — volume loading and normalization
- `src/metrics/` — quality, security, and performance metrics
- `experiments/` and `tests/` — experiment scripts and test modules

## Tech stack

Python · NumPy · nibabel · scikit-image · SciPy · matplotlib · liboqs-python

## Setup

Use Python 3 and install the declared dependencies:

```bash
python -m venv .venv
# Activate the environment, then:
pip install -r requirements.txt
```

The dependency set includes `liboqs-python`, which may require additional native tooling for the post-quantum backend.

## Running experiments and tests

The repository has experiment scripts under `experiments/` and pytest modules under `tests/`. There is no single documented command-line application; inspect an experiment script and its expected data inputs before running it. To run the existing test suite from the repository root:

```bash
pytest
```

## Data and research scope

MRI volumes and generated artifacts are present in the repository. This is an experimental research project, not a validated medical or production cryptography product. Review data provenance, privacy, cryptographic assumptions, and implementation limits before reuse. No environment variables or deployment link are documented.


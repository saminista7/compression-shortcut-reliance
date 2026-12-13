# compression-shortcut-reliance

When you make a medical image classifier smaller, does it start leaning more on shortcuts,
even if its accuracy does not change?

`ABSTRACT.md` explains what this is about. `docs/RESEARCH_GAP.md` has the reading and why I
think the question is open. `docs/PLAN.md` has the hypotheses and thresholds, written before
running anything.

**Status: work in progress, started December 2026. The first experiment is running and
there are no results here yet.**

## Background

A classifier can get a good score by reading the disease, or by reading something that just
happens to go with the disease in the training data, like which hospital the image came from
or how the file was compressed. If the test set has the same quirk, you cannot tell the two
apart from the score. This is known as shortcut learning and there is a lot of evidence for
it in medical imaging.

Models also get pruned, quantised and distilled before they are deployed, and the check that
nothing broke is that accuracy stayed about the same. That check cannot see the problem
above. So here I add a shortcut to the data at a known strength, show each model the same
patient image twice with only the shortcut changed, and count how often the prediction
follows the shortcut. I repeat that for four ways of shrinking a model.

## What is in here

    src/csr/shortcuts.py       add a shortcut at a set strength, build image pairs
    src/csr/reliance.py        flip rate, shortcut following rate, bootstrap by patient
    src/csr/models.py          ResNet-18 with a width multiplier
    src/csr/compress.py        magnitude pruning and weight quantisation
    scripts/prepare_brain.py   download the brain MRI set and build the variants
    scripts/run_grid.py        the experiment itself
    tests/
    docs/

The runner saves the raw predictions for every model on every test image under every
shortcut state, so all the numbers can be recomputed later from those files.

The second and third datasets and the analysis scripts are not written yet.

## Setup

Python 3.11 and a CUDA GPU. I am using an RTX 3060 with 12 GB.

    python -m venv .venv
    ./.venv/Scripts/python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
    ./.venv/Scripts/python -m pip install -e ".[dev]" h5py requests
    ./.venv/Scripts/python -m pytest

Get the data and build the arrays (about 900 MB download):

    ./.venv/Scripts/python scripts/prepare_brain.py fetch
    ./.venv/Scripts/python scripts/prepare_brain.py build

Run one cell, or the whole grid. It skips cells that are already done, so it can be stopped
and restarted:

    ./.venv/Scripts/python scripts/run_grid.py --folds 0 --channels tag --strengths 0.3333 1.0
    ./.venv/Scripts/python scripts/run_grid.py

## Data

No data is stored in this repo. The first experiment uses the Figshare brain tumour MRI set
from Cheng et al. I dropped 15 slices that were not 512 x 512, which leaves 3,049 slices
from 232 patients. HAM10000 and Camelyon17-WILDS are planned next. Check each licence before
you use them.

## Licence

MIT, see LICENSE.

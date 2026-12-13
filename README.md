# compression-shortcut-reliance

Does making a medical image classifier smaller change how much it leans on shortcuts, even
when its accuracy does not move?

`ABSTRACT.md` says what the research is for. `docs/RESEARCH_GAP.md` records the reading and
why the question is open. `docs/PLAN.md` holds the hypotheses and the thresholds, fixed
before any measurement.

**Status: work in progress, started December 2026. The first experiment is running and
there are no results here yet.**

## The idea in two paragraphs

A classifier can score well by reading the disease or by reading something that merely
travels with the disease in the training data, like which hospital the image came from or
how the file was compressed. A test set with the same quirk cannot tell these apart. That is
shortcut learning, and it is well documented in medical imaging.

Models are also pruned, quantised and distilled before deployment, and the check that this
was safe is that accuracy stayed about the same. That check is blind to exactly the thing
above. So this project plants a shortcut at a known strength, then shows each model the same
patient image twice with only the shortcut changed, and counts how often the prediction
follows the shortcut. It does that across four ways of shrinking a model and reports the
curve.

## What is in here

    src/csr/shortcuts.py   plant a shortcut at a set strength; build counterfactual pairs
    src/csr/reliance.py    flip rate, shortcut following rate, patient-clustered bootstrap
    src/csr/models.py      ResNet-18 with a width multiplier
    src/csr/compress.py    global magnitude pruning, per-channel weight quantisation
    scripts/prepare_brain.py   download the brain MRI set, build every shortcut variant
    scripts/run_grid.py    the experiment: train, shrink four ways, save raw predictions
    tests/                 each check runs the code on a case with a known answer
    docs/                  the gap and the plan

The first experiment (brain MRI, ResNet-18) is running. The second and third datasets and
the analysis scripts are not written yet. The plan lists them in order.

## Setup

Python 3.11.

    python -m venv .venv
    ./.venv/Scripts/python -m pip install -e ".[dev]"
    ./.venv/Scripts/python -m pytest

## Data

Nothing is stored or redistributed here. The plan uses three public sets, each with patient
or lesion identifiers: the Figshare brain tumour MRI set (Cheng et al.), HAM10000, and
Camelyon17-WILDS. Check each licence before use.

## Licence

MIT, see LICENSE.

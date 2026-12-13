# Plan

Written 13 December 2026, before any experiment. Thresholds below are fixed. Any later
change gets a dated entry in the change log at the bottom, and a threshold that is not met
is recorded as not met.

## Question

When a medical image classifier is made smaller, does it rely on a shortcut more, less, or
the same, at equal accuracy? Does the answer depend on how it was made smaller?

## The quantity being measured

For a trained model and a set of counterfactual pairs (same image, same anatomy, shortcut
set to a state that points at a wrong class):

- **Shortcut following rate (SFR).** Fraction of counterfactual images where the prediction
  equals the class the shortcut points at. A model that reads only anatomy scores about its
  ordinary confusion rate into that class. A model that reads only the shortcut scores 1.
- **Flip rate.** Fraction of pairs where the prediction differs between the two shortcut
  states. Zero for a model that ignores the shortcut.
- **Aligned accuracy.** Ordinary accuracy on a test set that carries the training shortcut.
  This is the number papers report, kept as the control.

Confidence intervals come from a bootstrap that resamples patients, not images.

## Design

**Datasets**, all with patient or lesion identifiers so splits are grouped:

| set | modality | why |
|---|---|---|
| Figshare brain tumour (Cheng et al.) | MRI, 3 classes, 233 patients | patient IDs; continuity with PruDensNet |
| HAM10000 | dermoscopy, 7 classes | lesion IDs; a second modality in colour |
| Camelyon17-WILDS | histopathology patches, 5 hospitals | the natural, unplanted shortcut |

**Shortcut channels**

1. JPEG history: class-linked quality factor, then decode and resize as a normal pipeline does
2. Resampling history: class-linked interpolation kernel
3. Corner tag: a small visible patch, the textbook case, used as the positive control
4. Hospital of origin (Camelyon17 only), by subsampling so that hospital correlates with label

**Shortcut strength in training**: agreement between shortcut and label of 0.5 (none, the
negative control), 0.8, 0.9, 0.95, 1.0.

**Ways of making the model small**

1. Magnitude pruning after training, with fine-tuning: 0, 50, 75, 90, 95, 98 % sparsity
2. Post-training quantisation: 8, 6, 4 bit
3. Distillation from the dense model into a narrower student
4. Small by design: the same architecture trained from scratch at reduced width

Base architectures: ResNet-18, MobileNetV3-Small, and PruDensNet. Five seeds per cell. The
grid is run on one RTX 3060 (12 GB); the brain MRI set goes first because it is smallest.

## Hypotheses

Stated so that each can fail.

- **H1 (existence).** At shortcut strength 0.95, at least one compression method changes SFR
  by at least 5 percentage points relative to the dense model, while aligned accuracy
  changes by less than 1 point. This is the "invisible to accuracy" claim.
- **H2 (direction).** Post-training magnitude pruning raises SFR. I state a direction so the
  test is honest; the opposite direction is equally publishable and will be reported as a
  refutation of H2, not reworded.
- **H3 (methods differ).** At matched aligned accuracy, the spread in SFR across the four
  methods exceeds the seed-to-seed spread within a method.
- **H4 (JPEG history is readable).** With JPEG history at strength 1.0 and images decoded
  and resized to 224, a dense ResNet-18 reaches SFR above 0.5 on the brain MRI set. If it
  does not, compression history is not a pixel-level channel at this resolution, which
  answers the question the header audits left open, in the negative.

## Controls that must pass before any result is believed

- Strength 0.5: SFR equals the base confusion rate within its interval. If not, the
  planting code leaks.
- Corner tag at strength 1.0: dense model SFR above 0.9. If not, the measurement cannot see
  a shortcut that is certainly there.
- Counterfactual pairs differ only in the shortcut: checked in pixels for the tag, and by
  construction for the encodings.
- No patient appears on both sides of any split: asserted in the loader, not assumed.

## What counts as a null

If H1 fails for every method on every dataset, the result is "ordinary compression does not
measurably change shortcut reliance up to 98 % sparsity and 4 bit", reported with intervals.
That is still useful, because it licenses the accuracy-only practice the field already
follows.

## Steps

0. Systematic search for prior work. Stop and reframe if this has been done.
1. Loaders with grouped splits and the leak assertion.
2. Controls on the brain MRI set with the corner tag, dense model only.
3. JPEG and resampling channels, dense model: settles H4.
4. Pruning sweep, then quantisation, distillation, width.
5. Natural-shortcut arm on Camelyon17.
6. Mechanism: linear probes for shortcut and for class at each layer, before and after
   compression; which is lost first.
7. Write-up. Target venues, in order: Medical Image Analysis, IEEE Transactions on Medical
   Imaging, npj Digital Medicine.

## Change log

- 2026-12-13: plan written.
- 2026-12-13, before any result was seen: the no-information control was written as
  strength 0.5, which is wrong for a 3 class problem. It is 1/3, where the shortcut state is
  uniform given the label. Fixed.
- 2026-12-13, before any result was seen: one cell (train, prune, quantise, distil, narrow)
  takes far longer on the RTX 3060 than I had allowed for. To fit the grid in about a night
  I dropped strength 0.9, leaving 1/3, 0.8, 0.95 and 1.0, cut training from 30 to 20 epochs,
  and use folds of a 5 fold patient split in place of five seeds on one split. Sparsity
  levels are 50, 75, 90, 95, 98 % and weight quantisation is 8, 6, 5, 4, 3, 2 bit, weights
  only. MobileNetV3 and PruDensNet are postponed until the ResNet-18 grid is done.

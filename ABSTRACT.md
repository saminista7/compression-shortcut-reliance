# Does a smaller model cheat more?

Shortcut reliance in compressed medical image classifiers

**Ahnaf Samin**
Independent research, Dhaka, Bangladesh
ORCID [0009-0004-1047-6632](https://orcid.org/0009-0004-1047-6632)

**Status: work in progress, started December 2026.** Not published and not peer reviewed.
The first experiment is running. There are no results in this repository yet.

---

## Abstract

Before a medical image classifier is deployed it is usually made smaller. It gets pruned,
quantised, distilled, or it is designed small in the first place. The usual argument that
this is safe is that test accuracy stays about the same.

There is a second, separate problem in this field. A classifier can score well without
looking at the disease at all, if something else in the image happens to go with the label
in the training data: which hospital the scan came from, a marker burned into a corner, how
the file was compressed. These are called shortcuts and they are well documented.

I could not find anyone who has measured how the first affects the second. Accuracy cannot
show it, because on a test set that carries the same shortcut, a model that reads the tumour
and a model that reads the hospital get the same score. The papers that come closest do not
agree. Work on compression says pruning keeps average accuracy and pushes the new errors
onto a small group of unusual cases. Work on robustness says pruning can remove reliance on
spurious features and suggests it as a fix. Neither was tested on medical images with a
measurement that isolates the shortcut.

So I measure it directly. I take a clean dataset split by patient and add a shortcut to it
at a strength I choose, which means I know how much it really tells the model. Then I show
each trained model the same patient image twice, with the anatomy identical and only the
shortcut changed, and count how often the prediction goes with the shortcut and not with the
anatomy. I do this for four ways of shrinking a model (pruning, quantisation, distillation,
and training a narrower network), at several sizes, and at several shortcut strengths.

Three of the shortcuts are added by me: JPEG compression history, resampling history, and a
visible corner tag. A fourth arm uses one that is already there, the hospital of origin in a
multi-centre histopathology set. The JPEG arm also answers something a recent audit left
open. That audit showed file headers can predict labels in public benchmarks, but said it
had not tested whether a network can pick up compression history from the decoded and
resized pixels it actually sees.

Whichever way it comes out is worth knowing. If smaller models lean on the shortcut more
while accuracy holds, then papers claiming a lightweight model matches a large one are
missing a safety check, and that includes my own PruDensNet paper. If they lean on it less,
pruning is a cheap fix and I want to understand why. If it depends on the method, people
choosing between pruning and distillation would finally have something to go on.

## What I think is new here

- A direct measurement of shortcut reliance against model compression on medical images,
  where the real strength of the shortcut is known because I set it.
- Pruning, quantisation, distillation and narrow training compared side by side. Most
  papers treat them as the same thing.
- A test of whether compression history survives decoding and resizing as something a
  network can use.
- One extra number that a paper on efficient models could report next to accuracy.

## Done so far

- The reading behind the question, with sources: `docs/RESEARCH_GAP.md`
- The plan, with hypotheses and pass or fail thresholds written down before running
  anything: `docs/PLAN.md`
- Data preparation for the Figshare brain tumour MRI set: 3,049 slices from 232 patients,
  split by patient.
- Code for adding the shortcuts, building the image pairs, and computing the metrics with
  confidence intervals resampled by patient. Every piece is tested on a case where the right
  answer is known.
- The models and the four compression methods, and the script that runs the experiment.

## Still to do

Finish the brain MRI runs, then the second and third datasets, the hospital arm, the
analysis of what the network keeps and loses internally, and the write-up.

## Code

Python, MIT licensed.

# Does a smaller model cheat more? Measuring what compression does to shortcut reliance in medical image classifiers

**Ahnaf Samin**
Independent research, Dhaka, Bangladesh
ORCID [0009-0004-1047-6632](https://orcid.org/0009-0004-1047-6632)

**Status: proposal, started 13 December 2026.** No experiment has been run. There are no
results in this repository yet. What exists is the research question, the reading behind it,
a plan with thresholds fixed before any measurement, and the tested measurement instrument.

---

## Abstract

Medical image classifiers are routinely made smaller before they are deployed: pruned,
quantised, distilled, or designed small from the start. The standard evidence that this is
safe is one number, test accuracy, which usually stays about the same. Separately, it is now
well documented that medical image classifiers often rely on shortcuts, signals that predict
the label in the training data without being the disease: which hospital the image came
from, a burned-in tag, how the file was compressed.

Nobody has measured how the first thing changes the second. Accuracy on a test set that
shares the training shortcut cannot see it, because a model that reads the tumour and a
model that reads the hospital score the same. The two literatures that could answer the
question disagree with each other. Work on compression reports that pruning keeps the
average and concentrates its errors on a small set of atypical examples. Work on robustness
reports that pruning can remove reliance on spurious features and is offered as a remedy.
Neither was measured on medical images with an instrument that isolates the shortcut.

This project measures it directly. A shortcut is planted in a clean, patient-split dataset
at a known strength, so that its true contribution is known by construction. Reliance is
then measured causally, on counterfactual pairs: the same patient image twice, identical
anatomy, only the shortcut changed. The fraction of predictions that follow the shortcut
instead of the anatomy is the quantity of interest. It is measured as a function of how the
model was compressed (pruning, quantisation, distillation, small by design), how hard, and
how strong the shortcut was in training.

Four shortcut channels are used. Three are planted: JPEG compression history, resampling
history, and a visible corner tag. One is natural and not planted at all: the hospital of
origin in a multi-centre histopathology set. The JPEG channel also settles a question a
recent audit left open on purpose: file headers predict labels in public benchmarks, but
whether a network can read compression history from resized, decoded pixels has not been
tested.

Either direction of result is a finding. If compression raises shortcut reliance while
accuracy holds, then every "lightweight model matches the large one" claim in this field is
missing a safety measurement, including the one in my own published work. If compression
lowers it, pruning is a free mitigation and the mechanism is worth stating. If the answer
depends on the kind of compression, that is the most useful result of the three, because
practitioners choose between them with no guidance today.

## What is new

1. The first causal measurement of shortcut reliance as a function of model compression in
   medical imaging, with the shortcut's true strength known by construction.
2. A separation of four ways of making a model small that the literature treats as one.
3. A direct test of whether compression history survives decode and resize as a usable
   signal, which existing header-level audits bound but do not answer.
4. A reporting recommendation: a single extra number, measured on counterfactual pairs, that
   an efficient-model paper can report next to accuracy.

## What exists so far

- The reading and the gap, with sources: `docs/RESEARCH_GAP.md`
- The plan, with hypotheses and thresholds fixed before measurement: `docs/PLAN.md`
- The measurement instrument: shortcut planting at a set correlation, counterfactual pairs,
  and the reliance metrics with a patient-clustered bootstrap. Each is tested against a case
  whose answer is known exactly: `src/csr/`, `tests/`

## Remaining

Everything empirical: data loaders with patient-level splits, the training and compression
sweep, the natural-shortcut arm, the mechanism probes, and the write-up.

## Code

Python, MIT licensed.

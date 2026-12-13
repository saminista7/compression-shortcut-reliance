# The gap, and how I checked it was one

Searched 13 December 2026. This file records what was read, what turned out to be already
done, and why the chosen question is still open. It is a search record, not a full review.
A proper systematic search (Scopus, PubMed, IEEE Xplore, arXiv listing) is step 0 of the
plan and may still find prior work that changes the framing.

## Directions I tested and dropped because they are taken

**Duplicate and patient-overlap leakage in public brain tumour MRI sets.** Crowded since
October 2026. One audit reports 28.8 % of test images in the main Kaggle set have a close
duplicate in training; another reports 36.25 % on the official split.
- Scores That Hold, Benchmarks That Leak, https://arxiv.org/pdf/2610.00421
- Duplicate- and Patient-Overlap Leakage in Brain MRI Tumor Classification, https://arxiv.org/pdf/2611.28161
- Northeastern leakage-free benchmark, https://www.khoury.northeastern.edu/new-ai-model-for-brain-tumor-detection-tackles-a-hidden-data-problem/

**Classifying brain tumours without the tumour.** Done.
- Clever Hans effect found in a widely used brain tumour MRI dataset, https://www.hal.inserm.fr/inserm-03873584

**Labels predictable from file headers (dimensions, quantisation tables, batch prefix).**
Done in November 2026, for mammography and for brain MRI.
- Label leakage through file headers, https://arxiv.org/html/2611.32899
- Leakage-Free Is Not Confounder-Free, https://arxiv.org/html/2611.27585v1
- DatasetDoctor (tooling), https://github.com/Ariful21m/DatasetDoctor

**Dataset of origin as a shortcut.** Done for mammography (source predicted at macro AUC
0.9998 after identical preprocessing).
- Dataset-Origin Signatures and Shortcut Learning in Screening Mammography AI, https://pith.science/paper/2607.15416

## What those papers leave open

The header audit on brain MRI says in so many words that its header-only probe is a bound on
how confounded source and label are, and not evidence of a channel the network uses, because
the network only sees resized, decoded pixels. Whether compression history survives that
step as a usable signal is not tested there. The mammography origin paper notes that proving
shortcut use needs a controlled exposure test. Both point at the same missing thing: a
causal measurement.

A scoping review of 173 papers (2010 to 2024) finds most medical imaging studies never test
for shortcut learning and asks for standard benchmarks and automatic detection.
- Detecting and Mitigating the Clever Hans Effect in Medical Imaging, https://dspace.mit.edu/handle/1721.1/162369

## The two literatures that disagree

**Compression concentrates harm.** Overall error stays flat after pruning or quantisation
while a small set of examples absorbs a disproportionate share of the new errors.
- Characterising Bias in Compressed Models, https://arxiv.org/pdf/2010.03058
- Pruning has a disparate impact on model accuracy, https://arxiv.org/pdf/2205.13574
- A 2026 review of efficient deep learning for clinical imaging states that compression can
  amplify dataset bias and that this is rarely audited,
  https://link.springer.com/article/10.1007/s44163-026-01706-1

**Pruning removes spurious reliance.** Sparse training and subnetwork extraction raise
worst-group accuracy on natural image benchmarks; surveys list pruning as a mitigation.
- REST, https://arxiv.org/pdf/2312.03044
- PruSC, https://github.com/aix-group/prusc
- Training Debiased Subnetworks with Contrastive Weight Pruning, https://arxiv.org/pdf/2210.05247
- Navigating Shortcuts, Spurious Correlations, and Confounders, https://arxiv.org/pdf/2412.05152

These are not strictly contradictory. The second group prunes *with the intention* of
removing the shortcut, often using group labels or a special objective. The first group
studies ordinary compression done for size. But what a hospital engineer does is the
ordinary kind, and what the ordinary kind does to shortcut reliance on medical images has
not been measured.

## What I could not find

Searches run, none of which returned a direct hit:

- pruning or quantisation and shortcut reliance in medical imaging
- per-patient prediction changes under compression in chest X-ray or dermatology
- whether lightweight models need more capacity once benchmark leakage is removed (closest:
  a NeurIPS 2025 mammography study showing small ViTs stay competitive after patient-level
  splits, https://neurips.cc/virtual/2025/133709, which measures accuracy, not reliance)
- counterfactual re-encoding tests of whether a classifier reads JPEG history

Also relevant as method background:
- Mitigating Shortcut Learning via Feature Disentanglement in Medical Imaging: A Benchmark
  Study, https://arxiv.org/abs/2602.18502

## The gap in one sentence

Model compression is validated by accuracy, shortcut reliance is invisible to accuracy, and
nobody has measured the second as a function of the first on medical images with the
shortcut's true strength known.

## Honest risks

- Someone may have published this in the general vision literature under words I did not
  search. Step 0 of the plan exists to find that before any GPU time is spent.
- The effect could be small in every arm. The plan fixes in advance what "no effect" means
  and commits to reporting it as a null with its confidence interval.
- Planted shortcuts are cleaner than real ones. That is why one arm uses a natural shortcut
  (hospital of origin) with no planting.

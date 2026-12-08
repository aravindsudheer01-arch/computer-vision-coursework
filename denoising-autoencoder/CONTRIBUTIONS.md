# Coursework provenance and contributions

**Author of the original submission:** Aravind Sudheer.
**Source:** Monash University, ECE4179, 2025 assignment, Task 2 — Denoising Autoencoder.
**Portfolio revision:** December 2026.

The comparison is based on the submitted notebook and its accompanying student
template. Original files remain in their existing locations and are not included
in this package. This project does not claim a novel autoencoder architecture.

| Area | Supplied coursework | Original submission | Portfolio revision |
| --- | --- | --- | --- |
| Problem/data | Face dataset, denoising task, resize transform and noise scale | Dataset access, Gaussian corruption and clipping | Input validation, dataset checksum and exact-duplicate check |
| Data split | Split/loaders exercise | 70/15/15 split | Fixed seeds, saved indices, validation actually used |
| Architecture | Linear encoder/decoder guidance, BatchNorm, LeakyReLU and sigmoid | 128-feature bottleneck, layer definitions, forward pass and slope 0.2 | Same architecture, explicit constructor configuration |
| Optimisation | Adam, 30 epochs and weight-decay guidance | Learning rate 0.001, summed-MSE training loop and metric normalisation | Retained settings; best checkpoint chosen only by validation |
| Evaluation | PSNR formula and requested comparisons | Prediction loop, per-image PSNR and reconstruction plots | Fixed evaluation noise, paired comparisons, saved per-image results |
| Reporting | Plotting tasks | Loss curves and clean/noisy/reconstructed panels | First-six selection rule, common image intensity scale, baseline chart |
| Reproducibility | Method skeletons | Working coursework training run | Checkpoint/reload, dependencies, repeat run and nine focused tests |

The original assignment defined an unused validation loader and monitored test
loss every epoch. This revision reserves test evaluation until after checkpoint
selection. It also fixes changing evaluation corruptions and the mismatch
between the noise used in displayed examples and in reported PSNR.

The fixed Gaussian baseline and the reproducible experiment packaging are new
portfolio additions. The data source and prescribed high-level network design
remain coursework contributions.

## Assistance and ownership

The original submission acknowledges AI assistance for PSNR implementation.
The portfolio cleanup, evaluation fixes, tests and documentation were also
prepared with AI assistance and verified through execution. These are identified
as later revisions, not represented as independently authored original coursework.
Aravind should be able to explain the dataset, forward pass, loss, gradient
updates, evaluation boundaries and limitations before using the project in interviews.

## What is deliberately unchanged

The original notebook and template, original course data, the 32×32 preprocessing,
the 128-unit bottleneck, activation functions, 30-epoch duration and original
summed-MSE optimisation have been preserved. The experiment is not expanded into
a larger model, deployment service or generative-AI application.

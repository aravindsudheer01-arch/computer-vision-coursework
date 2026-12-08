# Portfolio description

## Denoising grayscale images with a PyTorch autoencoder

**Monash ECE4179 coursework · Reproducible portfolio extension**

Implemented a shallow denoising autoencoder as part of my engineering coursework.
The model compresses a noisy 32×32 grayscale image into 128 features and reconstructs
a clean image. My original work implemented data preparation, the prescribed
network, training and PSNR evaluation.

For the portfolio edition, I revised the evaluation with AI assistance: fixed
data splits and evaluation noise, validation-only checkpoint selection, saved
model weights and a Gaussian-blur baseline. The revised model achieved **26.94 dB
mean PSNR** on 270 reserved test images, compared with **24.49 dB** for the fixed
baseline, under one synthetic-noise setting. Nine evaluation tests pass.

**Skills:** Python, PyTorch, neural networks, data pipelines, reconstruction loss,
model evaluation, reproducibility and visual error analysis.

**Scope:** Educational, image-level evaluation on supplied grayscale face data.
Subject-independent generalisation and real-world denoising are not established.

## Interview explanation

“The coursework gave us the task and network structure. I implemented the data
pipeline and training code. The important improvement in my portfolio version
is the evaluation: fresh noise helps during training, but validation and test
noise are fixed. Validation picks the best epoch; the test split is used only
after that choice. I compare the reconstructed images against the same clean
targets using per-image PSNR and a simple blur baseline. The model removes noise,
but some detail is smoothed, and the experiment doesn't prove it generalises
to new people or real camera noise.”

## Suggested assets

- `results/figures/test_psnr.png`: compact results card.
- `results/figures/learning_curve.png`: validation selection and training curve.
- `results/figures/denoising_comparison.png`: local review of paired results;
  establish dataset image publication terms before putting this on the website.

Use the coursework label alongside the project title. Credit the course scaffold
and distinguish original implementation from later portfolio revisions.

# Denoising autoencoder — coursework portfolio edition

**Aravind Sudheer · Monash University, ECE4179 (2025) · Revised December 2026**

A small PyTorch autoencoder that reconstructs 32×32 grayscale face images from
inputs corrupted with synthetic Gaussian noise. This is a completed university
exercise revised to demonstrate clear, reproducible evaluation. The architecture
remains deliberately simple: **1,024 → 128 → 1,024**, with batch normalisation,
LeakyReLU and a sigmoid output.

**Coursework credit:** the course provided the task, dataset, architecture
guidance and scaffold. My original submission implemented the data pipeline,
network, training and evaluation. The portfolio revision corrects evaluation
and adds reproducibility checks and a baseline. See [contributions](CONTRIBUTIONS.md).

## Explore the project

- [Executed notebook](denoising_autoencoder.ipynb): explanations, visible model
  and evaluation code, training output and figures.
- [Offline HTML preview](denoising_autoencoder.html): open in a browser; no
  Python installation or server needed. Expand “Show code” to inspect details.
- [Core implementation](autoencoder.py) and [training script](run_experiment.py).
- [Results](results/metrics.json), [per-image measurements](results/per_image_metrics.csv)
  and [portfolio description](PORTFOLIO_COPY.md).

![Learning curve using validation-only model selection](results/figures/learning_curve.png)

## Corrected experiment

The seeded 70/15/15 image split contains **1,260 training, 270 validation and
270 test images**. Training receives fresh noise; validation and test each get
a separate fixed noise realisation (σ=0.15, clipped to [0,1]). Exact duplicate
images after preprocessing are rejected before splitting.

The model trains for 30 epochs using the original architecture and hyperparameters.
Only validation MSE chooses the checkpoint. The selected model is saved, reloaded
and then evaluated on the reserved test split. All methods use identical noisy
inputs. The 3×3 Gaussian baseline is fixed in advance, without tuning.

| Method | Mean per-image PSNR ↑ | Mean per-pixel MSE ↓ |
| --- | ---: | ---: |
| Noisy input | 16.67 dB | 0.021557 |
| Fixed Gaussian blur | 24.49 dB | 0.003572 |
| Denoising autoencoder | **26.94 dB** | **0.002139** |

The selected checkpoint is epoch **30**, with validation MSE **0.002149**.
The autoencoder gains **10.27 dB over the noisy input** and **2.45 dB over this
Gaussian baseline** in this experiment. These are freshly executed portfolio
results, not copied from the original notebook. PSNR is averaged in dB across
images; it is not computed by taking the logarithm of the overall mean MSE.

![Test PSNR comparison](results/figures/test_psnr.png)

The training script also generates a local image comparison using the first six
examples in the seeded test order, without selecting high-scoring examples. It
uses a common [0,1] scale. Those derived face images are excluded from this public
package because their redistribution terms have not been established.

## What was fixed

- Replaced test-loss monitoring during training with validation-only selection.
- Fixed evaluation noise and reused the same predictions for metrics and figures.
- Recorded seeds, exact split indices, dataset checksum and dependency versions.
- Saved and reloaded the best validation checkpoint, with matching predictions.
- Added a fixed Gaussian baseline, per-image metrics and meaningful tests.
- Extracted this task from the larger assignment into a focused notebook.

## Run locally

Tested on CPU with Python 3.12.7. Use Python 3.11 or 3.12 with the pinned packages.
The original course dataset is not bundled; see [data instructions](data/README.md).
No GPU, network request or API key is needed after dependencies and data are available.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v

# Trains and writes metrics, a checkpoint and figures into results/.
python run_experiment.py --data /path/to/face_data.npy

# Alternatively, reruns the same experiment and rebuilds the executed notebook
# and offline preview. It overwrites only this project's generated outputs.
FACE_DATA_PATH=/path/to/face_data.npy python build_notebook.py
```

To run the `.ipynb` interactively, open it in VS Code/Jupyter with this environment.
Place an authorised data copy in `data/face_data.npy`, or set `FACE_DATA_PATH`
before starting Jupyter. Run from the project directory. The notebook embeds the
core code and imports the figure-formatting helper from `run_experiment.py`.

**Editing:** edit `autoencoder.py` for model/evaluation changes and
`run_experiment.py` for experiment settings or figures. `build_notebook.py`
regenerates the notebook from those files, so direct notebook edits are replaced
on the next build. Original coursework files are never used as output targets.

### Load the saved model without retraining

```python
import torch
from autoencoder import load_checkpoint

model, metadata = load_checkpoint('results/best_autoencoder.pt')
# noisy_images must be float tensors of shape (N, 1, 32, 32), in [0,1].
with torch.no_grad():
    reconstructed = model(noisy_images)
```

The checkpoint is a local generated artifact. It can be recreated from the
authorised dataset using the training command.

## Validation and limitations

Nine tests cover disjoint splits, duplicate rejection, fixed versus fresh noise,
known PSNR values, short-batch MSE weighting, the blur baseline, checkpoint
selection and checkpoint reload. A second complete run through the notebook
checks repeatability against the CLI run; see [verification](verification.json).

This is **one training seed, one synthetic noise level and one image-level split**.
Identities were not supplied, so the split is not verified to separate people.
The earlier coursework already used this dataset; the revised test split is
reserved within this experiment, not a new external benchmark. Results do not
establish performance on real camera noise, arbitrary photos or unseen people,
nor superiority to modern image-denoising methods. CPU/runtime versions can
affect results on a different machine.

## Publication scope

This is the public portfolio edition of the coursework project. Original submissions and templates remain unchanged outside this folder.
Raw course data, derived face arrays and trained weights are excluded by
`.gitignore`. Public notebook/HTML outputs contain the numerical charts only. The face-image
comparison is generated locally and ignored by Git. No raw dataset, original
assessment files, credentials or trained model weights are redistributed.

# Computer vision coursework — portfolio editions

**Aravind Sudheer · Monash University, ECE4076 & ECE4179 · revised December 2026**

Three educational projects based on completed university coursework. The templates defined the problems and scaffolding; my submissions filled in the implementations and experiments. These portfolio editions clean up the code, correct the explanations and add checks. They are not independent inventions or production systems.

![Computed panorama from the image-stitching notebook](figures/stitching_panorama.png)

![K-means colour reconstruction comparison](figures/kmeans_colour_comparison.png)

Butterfly photograph: Willem van Aken / CSIRO, [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/), subsampled and quantised. See [image attribution](ATTRIBUTION.md).

Portfolio case studies: [Image stitching](https://aravindsudheer01-arch.github.io/projects/image-stitching/) · [K-means](https://aravindsudheer01-arch.github.io/projects/kmeans-clustering/).

Autoencoder case study: [Denoising autoencoder](https://aravindsudheer01-arch.github.io/projects/denoising-autoencoder/).

## Open the projects

| Project | Executed notebook | Read-only preview | Main evidence |
| --- | --- | --- | --- |
| Image stitching with homographies | [image_stitching.ipynb](image_stitching.ipynb) | [image_stitching.html](image_stitching.html) | [Panorama](figures/stitching_panorama.png), [seam comparison](figures/stitching_comparison.png) |
| K-means colour and spatial clustering | [kmeans_clustering.ipynb](kmeans_clustering.ipynb) | [kmeans_clustering.html](kmeans_clustering.html) | [Colour comparison](figures/kmeans_colour_comparison.png), [spatial comparison](figures/kmeans_spatial_comparison.png) |
| Denoising autoencoder | [denoising_autoencoder.ipynb](denoising-autoencoder/denoising_autoencoder.ipynb) | [HTML preview](denoising-autoencoder/denoising_autoencoder.html) | [PSNR comparison](denoising-autoencoder/results/figures/test_psnr.png), [learning curve](denoising-autoencoder/results/figures/learning_curve.png) |

The HTML files include code in expandable sections and embedded outputs. No server, API key or network access is needed to view them. The core algorithms are visible in the notebooks. The autoencoder also uses its packaged figure-formatting helper.

## What changed

Read [CONTRIBUTIONS.md](CONTRIBUTIONS.md) for a project-by-project distinction between supplied coursework, original submission work and later improvements. [Portfolio copy](PORTFOLIO_COPY.md) provides short descriptions and interview talking points. [ATTRIBUTION.md](ATTRIBUTION.md) credits the image source and coursework.

- **Stitching:** consistent RGB, vectorised bilinear sampling, explicit coverage masks, last-row/column handling, relative paths, meaningful errors and alignment diagnostics. Removed a no-op brightness step and corrected the SIFT/FLANN claims to ORB/brute-force/RANSAC.
- **K-means:** corrected BGR/RGB displays and the mistaken parrot discussion; shared NumPy Lloyd implementation, bounded-memory assignments, normalised pixel coordinates, local random seeds, validation and loss checks. Described spatial clusters accurately without claiming connectivity or object detection.

The stitching viewport and seam remain manually chosen. K-means uses a subsampled image for a manageable demonstration. These choices are documented where they are used.

## Denoising autoencoder (ECE4179)

The [autoencoder project](denoising-autoencoder/README.md) has its own dependencies, data instructions and nine evaluation tests. Its [contribution breakdown](denoising-autoencoder/CONTRIBUTIONS.md) separates the coursework scaffold, original implementation and later evaluation fixes. The model achieves 26.94 dB mean PSNR on a reserved 270-image split, versus 24.49 dB for a fixed Gaussian baseline. This is a synthetic-noise, image-level experiment, not an external benchmark.

## Run image stitching and K-means locally

Tested with Python 3.12.7, NumPy 1.26.4, OpenCV 4.11.0 and Matplotlib 3.11.2. Use a separate virtual environment so this project does not change other projects' dependencies. The OpenCV distribution is pinned to the tested contrib build, although these examples use only its core features.

From this directory:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/build_notebooks.py
```

The build command executes both notebooks in order, saves fresh outputs and regenerates the HTML previews and figures. The core algorithms need only NumPy, OpenCV and Matplotlib. To interact with the notebooks, open them with an existing Jupyter/VS Code notebook setup, or install `jupyterlab` separately and run `jupyter lab` from this directory. Select the project environment as your kernel.

### Editing

For a small exploratory change, edit the `.ipynb` directly. For a lasting change that survives regeneration, edit its matching file in `notebook_sources/` and rebuild. The `# %%` markers separate cells; `# %% core` identifies functions loaded by the numerical tests. Rebuilding overwrites only this portfolio folder's generated notebooks, previews and figures, never the original coursework.

## Validation

`tests/test_algorithms.py` contains checks with known numerical answers, including a translated image, midpoint interpolation, a two-colour reconstruction and a disconnected-cluster counterexample. All plotted colour and spatial K-means runs assert non-increasing loss. See [execution_results.json](execution_results.json), [stitching metrics](figures/stitching_metrics.json) and [K-means metrics](figures/kmeans_metrics.json) for the executed results.

The tests establish correctness for the tested cases. They do not establish robustness across arbitrary photographs or a segmentation accuracy benchmark.

## Publication scope

This repository contains the revised portfolio editions. It excludes original assessment notebooks, lab PDFs and supplied solution screenshots. Those remain in their original local locations. No API keys are needed or included. The original-versus-template review and file-hash audit are kept outside the public repository.

# Validation record — 8 December 2026

Both portfolio notebooks were executed from a fresh namespace, in cell order, using their packaged input files and relative paths. The image-stitching notebook contains nine executed code cells; the K-means notebook contains seven. Saved notebook outputs and HTML previews were regenerated, rather than copied from the old submissions. The exported figures were visually reviewed, including RGB colour, layout and caption spacing.

## Numerical checks

All **15 tests** passed in `tests/test_algorithms.py`:

- Bilinear midpoint, exact image boundary, invalid coordinates and RGB channel preservation.
- Identity warp, known translation direction, coverage masks and a known linear-blend midpoint.
- Homogeneous point projection, missing-image handling and featureless-image rejection.
- Exact reconstruction of a synthetic two-colour image.
- Non-increasing Lloyd loss, agreement between returned loss and reconstruction, and correct mean centroids.
- Identical results across different assignment batch sizes.
- Finite handling of empty clusters on a constant image.
- Invalid K, iteration count, batch size, spatial weight and non-finite image rejection.
- Resolution-independent normalised coordinate endpoints.
- Preservation of NumPy's global random state.
- A disconnected-cluster counterexample and known cluster bounding boxes.

The plotted colour runs (K = 2, 3, 5, 7, 10) and spatial runs (K = 50, weights = 0, 0.5, 1, 2) also assert non-increasing objective values. They use a 400×260 RGB image and seed 42. These figures demonstrate the methods; they are not an external accuracy benchmark.

## Stitching result

On the packaged additional photo pair, the executed RGB pipeline found 149 mutual ORB matches and retained 36 RANSAC inliers, with median inlier reprojection error approximately 0.502 pixels. The manually selected displayed viewport has full pixel coverage. See `figures/stitching_metrics.json` for exact values. This does not rule out local alignment artifacts, and the inlier error is not an independent test-set measurement.

The output differs slightly from the old grayscale run because this revision loads and processes the image through a consistent RGB pipeline. The prior review's grayscale metrics should not be substituted for this run's results.

## Preservation and publication

SHA-256 checks before and after preparation confirmed that both original submissions and both templates are unchanged. The audit, including their original local paths, is stored outside this portfolio package. No original assessment files were replaced and no credentials are required. Preparation and local validation preceded the separately authorised GitHub and portfolio publication.

## Denoising autoencoder addition

The ECE4179 autoencoder is packaged separately under `denoising-autoencoder/`. Its 11-code-cell notebook is executed, nine evaluation tests pass, and repeated seeded runs match. See [verification](denoising-autoencoder/verification.json) and [results](denoising-autoencoder/results/metrics.json). The original 15 algorithm tests above describe the stitching/K-means projects; the autoencoder checks add nine further tests. Public outputs omit supplied face images and retain only computed numerical charts.

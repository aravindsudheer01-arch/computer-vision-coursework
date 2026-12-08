# Coursework provenance and contribution record

These are revisions of Aravind Sudheer's Monash ECE4076 Lab 2 and Lab 3 submissions. The source files and supplied templates were compared before editing. The original files have not been overwritten. “Original submission” below identifies code present beyond the supplied template; it is not a claim about whether assistance was used when that code was originally written.

## Image stitching

### Supplied by the coursework

- The homography/interpolation/stitching/blending task sequence and prompts.
- A sample image pair, five test coordinates and a fixed left-to-right homography.
- An extension task using an additional photo pair and feature-based alignment.
- Guidance about permitted libraries and discussion topics.

### Present in my original submission beyond the template

- Projection and visualisation of the test points.
- Bilinear interpolation, per-pixel mapping into the right image and a stitched canvas.
- A manually placed seam with a linear blending strip.
- An additional photo-pair experiment using OpenCV ORB descriptors, brute-force Hamming matches and RANSAC homography estimation.
- Discussion of the results, with inaccuracies corrected in the portfolio revision.

### Added or changed for the portfolio, December 2026

- Consolidated duplicate interpolation code and vectorised the coordinate sampling.
- Used RGB consistently for the additional photo-pair demonstration; the original stitching computation used grayscale.
- Defined exact-edge sampling and separate valid-pixel masks.
- Removed absolute machine-specific input paths and redundant hardcoded projected values.
- Added guards for unreadable files, missing features and failed transforms.
- Reported matches, inliers, inlier reprojection error and displayed coverage.
- Removed the brightness multiplication by one and its unsupported exposure-normalisation claim.
- Replaced incorrect SIFT/FLANN/ratio-test descriptions with the algorithms actually used.
- Made the manual canvas, seam, blend width and crop explicit settings. The fixed-homography point calculation is retained as an explanatory example; the publishable visual demonstration concentrates on the additional photo pair rather than republishing the supplied lab sample pair.
- Added fresh outputs, tests, previews and portfolio documentation.

## K-means

### Supplied by the coursework

- Butterfly image, image-loading/display code, function signature and seed convention.
- Written Lloyd-iteration steps and partially completed function scaffold.
- Tasks to compare K, include pixel position and draw boxes around clusters.

### Present in my original submission beyond the template

- Pixel-distance calculation, cluster assignments and mean-centroid updates in NumPy.
- Loss tracking, quantised reconstruction and comparisons across K values.
- Colour-plus-coordinate clustering, experiments with spatial scale and cluster bounding boxes.
- Discussion, including incorrect image-specific and connectivity claims corrected below.

### Added or changed for the portfolio, December 2026

- Converted BGR to RGB once when loading, fixing swapped-colour visualisations.
- Replaced duplicated colour/spatial algorithms with one readable Lloyd loop.
- Batched distances to avoid allocating a full image × K × feature tensor.
- Normalised positions to [0, 1]; new spatial weights are not directly equivalent to the original raw-pixel scales.
- Used a local random generator, validated arguments and added an early-stop tolerance/unchanged-label check.
- Kept empty centroids in place and documented this policy.
- Used a 400×260 subsampled demonstration image; recorded the input and demonstration sizes.
- Replaced references to a parrot with observations about the Ulysses butterfly, and discussed only settings actually run.
- Removed the guarantee of connected superpixels. Kept the simpler spatial-clustering method and explicitly documented that connectivity post-processing would be future work.
- Distinguished cluster bounding boxes from object detections; boxes can overlap.
- Added numerical tests, fresh outputs, image attribution and portfolio descriptions.

## Assistance and scope

The December 2026 cleanup, tests and explanatory edits were prepared with AI assistance. This does not transfer the original template's authorship or the established algorithms' invention to the student. OpenCV supplies feature extraction, matching and RANSAC; NumPy implementations cover interpolation, warping/blending and the Lloyd clustering loop.

These are portfolio revisions, not replacement assessment submissions. The original notebooks are retained for an honest comparison.

## Denoising autoencoder — ECE4179

See the [separate contribution breakdown](denoising-autoencoder/CONTRIBUTIONS.md) for the supplied task and architecture, Aravind’s original implementation, and the later evaluation/reproducibility improvements. The original assignment remains unchanged.

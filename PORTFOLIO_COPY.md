# Portfolio descriptions

## Image stitching with homographies

**Label:** Computer vision · University coursework, extended for portfolio

**Short description:** Built a NumPy image-stitching pipeline as part of Monash ECE4076 coursework, implementing bilinear interpolation, image mapping and seam blending. Applied OpenCV ORB matching and RANSAC to an additional photo pair, then refined the notebook with alignment diagnostics, edge handling and reproducible outputs.

**Contribution:** The course provided the task structure and a reference transform. My submission implemented the interpolation and stitching steps and completed the additional-image experiment. The portfolio revision consolidates the code, adds tests and corrects the technical explanation.

**Tools:** Python, NumPy, OpenCV, Matplotlib.

**Evidence:** `figures/stitching_panorama.png` for the main image; `figures/stitching_matches.png` for feature correspondences; `figures/stitching_comparison.png` for the hard-seam/blend comparison. Metrics are in `figures/stitching_metrics.json`.

**Limit:** This two-view demonstration uses a manually selected viewport and seam. It is not a general automatic panorama application. Reprojection error measures agreement on fitted inliers, not independent geometric accuracy.

**Interview explanation:** “The homography maps left-image coordinates into the right view. I iterate over the output coordinates using NumPy arrays, map them through that transform, and sample the right image with bilinear interpolation. I use validity masks to distinguish missing coverage from black pixels, then blend the overlapping views across a chosen strip. OpenCV handles ORB, matching and RANSAC; the mapping, sampling and blend are explicit in the notebook.”

## K-means colour and spatial clustering

**Label:** Machine learning fundamentals · University coursework, extended for portfolio

**Short description:** Implemented Lloyd's K-means algorithm in NumPy to quantise image colours, track reconstruction loss and compare palette sizes. Added pixel-position features to investigate spatial clustering and visualised cluster bounding boxes, with tests and a clear discussion of connectivity limitations.

**Contribution:** Starting from the course scaffold, my submission completed assignments, centroid updates, loss tracking, spatial features and experiments. The portfolio revision fixes RGB display, normalises coordinates, batches distance calculations and documents the difference between clusters and object detections.

**Tools:** Python, NumPy, Matplotlib; OpenCV for image loading and test diagnostics.

**Evidence:** `figures/kmeans_colour_comparison.png` for the main image; `figures/kmeans_loss.png` for convergence; `figures/kmeans_spatial_comparison.png` for the effect of position. Measured results are in `figures/kmeans_metrics.json`.

**Limit:** One sample image and one initialisation per setting. Spatial K-means does not guarantee connected superpixels; cluster boxes are not semantic detections. Lower reconstruction loss alone is not a segmentation quality score.

**Interview explanation:** “Each pixel is a feature vector. I initialise K centres from pixels, assign each vector to the nearest centre and update each centre to its members' mean. I track squared-distance loss. Adding normalised x and y coordinates encourages nearby pixels to cluster together, but connectivity is not guaranteed. I batch distance calculations to keep temporary memory bounded.”

**Required image credit when publishing:** Ulysses Butterfly — Willem van Aken / CSIRO, CC BY 3.0. Subsampled and transformed for clustering. Link to the source and licence in ATTRIBUTION.md.

## Suggested ordering

Lead with **image stitching** for robotics/computer-vision audiences because its visual result and geometric reasoning are easy to inspect. Use **K-means** as supporting evidence of machine-learning fundamentals and numerical implementation. Keep both labelled as coursework, with the post-coursework refinements identified. Neither should be described as an original research method or industrial deployment.

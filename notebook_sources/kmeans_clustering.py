# %% [markdown]
# # K-means from scratch: colour and spatial clustering
# **Aravind Sudheer · Monash University ECE4076 coursework, revised for portfolio · December 2026**
#
# This project revisits my Lab 3 submission. It is a coursework implementation of an established algorithm, not a new clustering method.
#
# **Coursework supplied:** the butterfly image, image-loading example, K-means function scaffold, algorithm steps and tasks for spatial clustering and bounding boxes.
#
# **My original submission added:** distance-based assignments, centroid updates, loss tracking, colour quantisation, experiments with K, position-weighted features and cluster bounding boxes.
#
# **Portfolio revision added:** consistent RGB handling, corrected butterfly-specific discussion, bounded-memory assignments, normalised coordinates, local random seeds, argument checks and regression tests. Prepared with AI assistance after the coursework; these improvements are separate from the original submission.
#
# Ordinary spatial K-means does **not** guarantee connected superpixels. This notebook describes its outputs as spatial clusters and box candidates, not object detections or a complete SLIC implementation.

# %%
from pathlib import Path
import json
import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

FIGURES = Path('figures')
FIGURES.mkdir(exist_ok=True)
plt.rcParams.update({'figure.dpi': 110, 'axes.titlesize': 11})
bgr = cv2.imread('data/kmeans/butterfly.jpg')
if bgr is None:
    raise FileNotFoundError('Run from the project root; data/kmeans/butterfly.jpg is required.')
rgb_full = bgr[:, :, ::-1].astype(np.float64) / 255.
# Subsample consistently for a quick, reproducible demonstration; no image-resize library is needed.
image = rgb_full[::2, ::2].copy()
print(f'Input: {rgb_full.shape[1]} × {rgb_full.shape[0]}; demo: {image.shape[1]} × {image.shape[0]}')
plt.figure(figsize=(8, 5))
plt.imshow(image)
plt.title('Ulysses butterfly — RGB input')
plt.axis('off')
plt.figtext(.5, .01, 'Willem van Aken / CSIRO · CC BY 3.0 · subsampled from supplied image', ha='center', fontsize=8)
plt.show()

# %% [markdown]
# ## 1. The Lloyd iteration
# Flatten the image into one feature vector per pixel. Start with K sampled pixel vectors; assign each pixel to its closest centroid; replace each centroid with the mean of its assigned pixels. Repeat up to the iteration limit.
#
# The objective is the sum of squared Euclidean distances (SSE). Each assignment/update step should not increase this objective, apart from floating-point round-off. A cluster receiving no pixels keeps its previous centroid. This is simple and well-defined, although fewer than K clusters may be occupied on images with repeated colours.
#
# The same implementation supports both colour and colour-plus-position features. Distances are calculated in batches so we do not allocate an entire pixels × K × features array. No scikit-learn KMeans or OpenCV clustering routine is used.

# %% core
def positive_integer(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f'{name} must be a positive integer.')


def assign_clusters(features, centres, batch_size):
    labels = np.empty(len(features), dtype=int)
    for start in range(0, len(features), batch_size):
        stop = min(start + batch_size, len(features))
        # At most batch_size × K × feature_count differences are held at once.
        difference = features[start:stop, None, :] - centres[None, :, :]
        squared_distance = np.sum(difference * difference, axis=2)
        labels[start:stop] = np.argmin(squared_distance, axis=1)
    return labels


def lloyd_kmeans(features, K=3, iters=20, seed=42, batch_size=2048, tolerance=1e-6):
    features = np.asarray(features, dtype=np.float64)
    for name, value in [('K', K), ('iters', iters), ('batch_size', batch_size)]:
        positive_integer(value, name)
    if features.ndim != 2 or min(features.shape) == 0 or not np.isfinite(features).all():
        raise ValueError('Features must be a non-empty, finite NxD array.')
    if K > len(features):
        raise ValueError('K cannot exceed the number of pixels.')
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError('tolerance must be finite and non-negative.')
    rng = np.random.default_rng(seed)  # does not reset NumPy's global random state
    centres = features[rng.choice(len(features), K, replace=False)].copy()
    losses = []
    previous_labels = None
    for iteration in range(iters):
        labels = assign_clusters(features, centres, batch_size)
        new_centres = centres.copy()
        for k in range(K):
            members = features[labels == k]
            if len(members):
                new_centres[k] = members.mean(axis=0)
        loss = float(np.sum((features - new_centres[labels]) ** 2))
        losses.append(loss)
        shift = float(np.max(np.linalg.norm(new_centres - centres, axis=1)))
        centres = new_centres
        unchanged = previous_labels is not None and np.array_equal(labels, previous_labels)
        if unchanged or shift <= tolerance:
            break
        previous_labels = labels.copy()
    # Returned labels/means are from the same final completed update step.
    # At the iteration cap they need not yet form a converged fixed point.
    return np.asarray(losses), labels, centres


def image_features(image, spatial_weight=0.):
    image = np.asarray(image, dtype=np.float64)
    if image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) == 0:
        raise ValueError('Expected a non-empty HxWx3 RGB image.')
    if not np.isfinite(image).all() or image.min() < 0 or image.max() > 1:
        raise ValueError('RGB values must be finite and lie in [0, 1].')
    if not np.isfinite(spatial_weight) or spatial_weight < 0:
        raise ValueError('spatial_weight must be finite and non-negative.')
    colours = image.reshape(-1, 3)
    if spatial_weight == 0:
        return colours
    height, width = image.shape[:2]
    y, x = np.indices((height, width))
    # Both coordinates lie in [0, 1], regardless of image resolution.
    position = np.column_stack([x.ravel() / max(width - 1, 1), y.ravel() / max(height - 1, 1)])
    return np.column_stack([colours, spatial_weight * position])


def kmeans(image, K=3, iters=20, spatial_weight=0., seed=42, batch_size=2048):
    features = image_features(image, spatial_weight)
    losses, labels, centres = lloyd_kmeans(features, K, iters, seed, batch_size)
    return losses, labels.reshape(image.shape[:2]), centres[labels, :3].reshape(image.shape)

# %% [markdown]
# ## 2. Colour quantisation: what changes with K?
# Increasing K allows more colour detail, but SSE alone does not identify a uniquely best K. Here the goal is to inspect the trade-off between a compact palette and retained butterfly detail. All runs use the same image and seed; they are single initialisations, not a multi-start benchmark.

# %%
colour_runs = {}
fig, axes = plt.subplots(2, 3, figsize=(12, 7.6))
axes.flat[0].imshow(image)
axes.flat[0].set_title('Original RGB')
for ax, K in zip(list(axes.flat)[1:], [2, 3, 5, 7, 10]):
    losses, labels, quantised = kmeans(image, K=K, iters=25)
    assert np.all(np.diff(losses) <= 1e-7)
    colour_runs[K] = (losses, labels, quantised)
    ax.imshow(quantised)
    ax.set_title(f'K = {K} · SSE/pixel = {losses[-1] / image.shape[0] / image.shape[1]:.4f}')
for ax in axes.flat:
    ax.axis('off')
fig.suptitle('Colour quantisation with K-means implemented in NumPy', fontsize=15)
fig.text(.5, .01, 'Input: Willem van Aken / CSIRO · CC BY 3.0 · subsampled and quantised', ha='center', fontsize=8)
fig.subplots_adjust(left=.02, right=.98, bottom=.09, top=.88, hspace=.25, wspace=.05)
fig.savefig(FIGURES / 'kmeans_colour_comparison.png', bbox_inches='tight')
plt.show()

# %%
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
for K, (losses, _, _) in colour_runs.items():
    axes[0].plot(np.arange(1, len(losses) + 1), losses / (image.shape[0] * image.shape[1]), label=f'K={K}')
axes[0].set(xlabel='Completed update', ylabel='Colour SSE / pixel', title='Optimisation history')
axes[0].legend(ncol=2)
axes[1].plot(list(colour_runs), [run[0][-1] / (image.shape[0] * image.shape[1]) for run in colour_runs.values()], 'o-')
axes[1].set(xlabel='K', ylabel='Final colour SSE / pixel', title='Palette size versus reconstruction error')
fig.tight_layout()
fig.savefig(FIGURES / 'kmeans_loss.png', bbox_inches='tight')
plt.show()

# %% [markdown]
# ## 3. Add position to the feature vector
# Each pixel becomes `[R, G, B, weight*x_normalised, weight*y_normalised]`. With weight zero, only colour matters. Increasing the weight favours spatial proximity. The weight is squared inside the squared-distance objective.
#
# The original submission used raw pixel coordinates. Those settings depended on image size and could overwhelm RGB values. This revision normalises x and y to [0, 1]; the weights below therefore have a different meaning from the old raw-coordinate scales.
#
# Compare weights using the images, not the total loss across different weights: changing the weight changes the objective itself. This is global spatial K-means, without local search or connectivity enforcement.

# %%
spatial_runs = {}
fig, axes = plt.subplots(2, 4, figsize=(14, 7.0))
for column, weight in enumerate([0., .5, 1., 2.]):
    losses, labels, quantised = kmeans(image, K=50, iters=20, spatial_weight=weight)
    assert np.all(np.diff(losses) <= 1e-7)
    spatial_runs[weight] = (losses, labels, quantised)
    axes[0, column].imshow(quantised)
    axes[0, column].set_title(f'Position weight = {weight:g}')
    axes[1, column].imshow(labels, cmap='nipy_spectral', vmin=0, vmax=49, interpolation='nearest')
    axes[1, column].set_title('Cluster IDs (arbitrary colours)')
for ax in axes.flat:
    ax.axis('off')
fig.suptitle('50 clusters: adding position encourages more local regions', fontsize=15)
fig.text(.5, .01, 'Input: Willem van Aken / CSIRO · CC BY 3.0 · subsampled and clustered', ha='center', fontsize=8)
fig.subplots_adjust(left=.02, right=.98, bottom=.09, top=.87, hspace=.27, wspace=.05)
fig.savefig(FIGURES / 'kmeans_spatial_comparison.png', bbox_inches='tight')
plt.show()

# %% [markdown]
# ## 4. Cluster boxes are not object detections
# For a ten-cluster example, draw each cluster's minimum enclosing axis-aligned rectangle. A box may contain pixels from other clusters and boxes may overlap. No label here means “butterfly”, “wing” or any other semantic class.

# %% core
def cluster_boxes(labels):
    boxes = []
    for cluster_id in np.unique(labels):
        y, x = np.where(labels == cluster_id)
        boxes.append((int(cluster_id), int(x.min()), int(y.min()), int(x.max()), int(y.max())))
    return boxes

# %%
box_losses, box_labels, box_quantised = kmeans(image, K=10, iters=25, spatial_weight=1.)
boxes = cluster_boxes(box_labels)
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
axes[0].imshow(box_labels, cmap='tab10', interpolation='nearest')
axes[0].set_title('Ten spatial clusters')
axes[1].imshow(image)
for cluster_id, x0, y0, x1, y1 in boxes:
    axes[1].add_patch(Rectangle((x0 - .5, y0 - .5), x1 - x0 + 1, y1 - y0 + 1,
                               fill=False, edgecolor='yellow', linewidth=1))
axes[1].set_title('Cluster boxes — not detected objects')
for ax in axes:
    ax.axis('off')
fig.text(.5, .01, 'Input: Willem van Aken / CSIRO · CC BY 3.0 · clustering and box overlays', ha='center', fontsize=8)
fig.tight_layout(rect=[0, .05, 1, 1])
fig.savefig(FIGURES / 'kmeans_boxes.png', bbox_inches='tight')
plt.show()
metrics = {
    'demo_shape': list(image.shape), 'seed': 42,
    'colour': {str(K): {'initial_sse': float(run[0][0]), 'final_sse': float(run[0][-1]),
                        'updates': len(run[0]), 'nonincreasing': bool(np.all(np.diff(run[0]) <= 1e-7))}
               for K, run in colour_runs.items()},
    'spatial': {str(w): {'final_sse': float(run[0][-1]), 'updates': len(run[0]),
                         'nonincreasing': bool(np.all(np.diff(run[0]) <= 1e-7))}
                for w, run in spatial_runs.items()},
}
(FIGURES / 'kmeans_metrics.json').write_text(json.dumps(metrics, indent=2))

# %% [markdown]
# ## What the experiments demonstrate
# The butterfly's blue wings, dark borders and surrounding background give useful colour regions to compare. The original write-up mistakenly discussed a parrot and untested spatial scales; this revision refers to the actual image and settings shown above.
#
# Small K values discard fine colour differences; additional centroids retain more detail at greater computational cost. Position features favour locally grouped pixels, but can split a visually similar area or join disconnected pixels. A synthetic disconnected-region counterexample is covered by the tests.
#
# **Limitations:** one image, one seed per setting, an iteration cap and no semantic ground truth. A decreasing loss demonstrates progress on the defined clustering objective, not object-recognition accuracy. This is not a trained image classifier.
#
# **Next experiment:** compare several seeds and add an explicit connectivity post-processing step before calling the output superpixels.
#
# **Image credit:** “Ulysses Butterfly”, Willem van Aken / CSIRO, 2007, [ScienceImage 3831](https://commons.wikimedia.org/wiki/File:CSIRO_ScienceImage_3831_Ulysses_Butterfly.jpg), [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/). The course supplied an 800×519 version; this demonstration subsamples it and produces quantised, labelled and annotated derivatives. No endorsement is implied.

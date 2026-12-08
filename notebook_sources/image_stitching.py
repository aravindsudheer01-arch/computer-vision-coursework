# %% [markdown]
# # Image stitching with homographies
# **Aravind Sudheer · Monash University ECE4076 coursework, revised for portfolio · December 2026**
#
# This is a cleaned and re-tested version of my Lab 2 submission, not an independently invented algorithm or a production panorama system.
#
# **Coursework supplied:** the task sequence, sample images, test coordinates and a fixed homography; permission to use OpenCV for feature matching and homography estimation.
#
# **My original submission added:** point projection, bilinear interpolation, inverse image mapping, a linear blend at the seam, and an additional photo-pair experiment using ORB, brute-force matching and RANSAC.
#
# **Portfolio revision added:** reusable vectorised sampling, explicit edge handling and masks, relative paths, failure checks, reproducible execution, measured alignment diagnostics and corrected explanations. These refinements were prepared with AI assistance after the coursework. They are not presented as part of the original submission.
#
# The original submission and template are preserved separately. This notebook uses the additional photo pair from my submission; it does not redistribute the lab's example solution images.

# %%
from pathlib import Path
import json
import cv2
import numpy as np
import matplotlib.pyplot as plt

DATA = Path('data/stitching')
FIGURES = Path('figures')
FIGURES.mkdir(exist_ok=True)
plt.rcParams.update({'figure.dpi': 110, 'axes.titlesize': 12})

# %% [markdown]
# ## 1. Load the two views
# OpenCV loads BGR. Convert once at the boundary and use RGB throughout the notebook.
# Run from the project root so the relative data paths resolve.

# %% core
def read_rgb(path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f'Cannot load image: {path}')
    return image[:, :, ::-1].astype(np.float64) / 255.0


def map_points(points, H):
    """Map Nx2 points with H, then divide by the homogeneous coordinate."""
    points = np.asarray(points, dtype=float)
    H = np.asarray(H, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or H.shape != (3, 3):
        raise ValueError('Expected Nx2 points and a 3x3 homography.')
    if not np.isfinite(points).all() or not np.isfinite(H).all():
        raise ValueError('Points and homography must be finite.')
    mapped = np.column_stack([points, np.ones(len(points))]) @ H.T
    if np.any(np.abs(mapped[:, 2]) < 1e-10):
        raise ValueError('A point maps to infinity under this homography.')
    return mapped[:, :2] / mapped[:, 2:3]

# %%
left = read_rgb(DATA / 'left.jpg')
right = read_rgb(DATA / 'right.jpg')
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
for ax, image, title in zip(axes, [left, right], ['Left view', 'Right view']):
    ax.imshow(image)
    ax.set_title(title)
    ax.axis('off')
fig.tight_layout()
fig.savefig(FIGURES / 'stitching_inputs.png', bbox_inches='tight')
plt.show()

# %% [markdown]
# ## 2. From matched features to a homography
# ORB detects keypoints and computes binary descriptors. A brute-force Hamming matcher keeps mutually best matches (`crossCheck=True`). RANSAC estimates a homography while rejecting inconsistent matches.
#
# **Direction matters:** `H` maps **left coordinates to right coordinates**. Later, each output pixel uses H to ask where to sample the right image. That is inverse mapping from the output canvas into the source image.
#
# This uses OpenCV's ORB, matcher and RANSAC implementations; it does not implement those algorithms from scratch. The original discussion incorrectly referred to SIFT, FLANN and Lowe's ratio test. None of those are used here.

# %% core
def estimate_homography(left, right, threshold=1.0):
    cv2.setRNGSeed(42)
    orb = cv2.ORB_create(nfeatures=500)
    gray_left = cv2.cvtColor((left * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    gray_right = cv2.cvtColor((right * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    kp_left, desc_left = orb.detectAndCompute(gray_left, None)
    kp_right, desc_right = orb.detectAndCompute(gray_right, None)
    if desc_left is None or desc_right is None:
        raise ValueError('No usable features: try overlapping, textured images.')
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = sorted(matcher.match(desc_left, desc_right), key=lambda match: match.distance)
    if len(matches) < 4:
        raise ValueError('At least four matches are required for a homography.')
    p_left = np.array([kp_left[m.queryIdx].pt for m in matches])
    p_right = np.array([kp_right[m.trainIdx].pt for m in matches])
    H, mask = cv2.findHomography(p_left, p_right, cv2.RANSAC, threshold)
    if H is None or mask is None or not np.isfinite(H).all() or np.linalg.matrix_rank(H) < 3:
        raise ValueError('Homography estimation failed; the views may not align.')
    inliers = mask.ravel().astype(bool)
    if inliers.sum() < 4:
        raise ValueError('Too few RANSAC inliers for stitching.')
    errors = np.linalg.norm(map_points(p_left[inliers], H) - p_right[inliers], axis=1)
    diagnostics = {
        'keypoints_left': len(kp_left), 'keypoints_right': len(kp_right),
        'matches': len(matches), 'inliers': int(inliers.sum()),
        'median_inlier_error_px': float(np.median(errors)),
        'ransac_threshold_px': threshold,
    }
    return H, p_left, p_right, inliers, diagnostics

# %%
H, p_left, p_right, inliers, diagnostics = estimate_homography(left, right)
print('Left-to-right homography:\n', np.round(H, 6))
print(json.dumps(diagnostics, indent=2))
# Show only RANSAC inliers so the visualisation is readable.
fig, ax = plt.subplots(figsize=(12, 4.8))
ax.imshow(np.concatenate([left, right], axis=1))
for a, b in zip(p_left[inliers], p_right[inliers]):
    ax.plot([a[0], b[0] + left.shape[1]], [a[1], b[1]], '-', color='#39a080', alpha=.6, lw=.7)
ax.set_title(f"ORB correspondences retained by RANSAC: {inliers.sum()} / {len(inliers)}")
ax.axis('off')
fig.tight_layout()
fig.savefig(FIGURES / 'stitching_matches.png', bbox_inches='tight')
plt.show()

# %% [markdown]
# ## 3. Bilinear interpolation in NumPy
# A projected coordinate usually falls between four pixels. Blend the four values using the fractional x and y offsets.
#
# The revision accepts arrays of coordinates to avoid slow Python loops. An exact last-row or last-column coordinate is valid: its neighbours are clamped to the image edge. Coordinates outside the image return zero **and a false validity mask**. This distinguishes missing coverage from a genuinely black pixel.

# %% core
def bilinear_sample(image, x, y):
    """Sample grayscale or RGB arrays. Return (values, valid_mask)."""
    image = np.asarray(image, dtype=float)
    if image.ndim not in (2, 3) or min(image.shape[:2]) == 0:
        raise ValueError('Expected a non-empty grayscale or colour image.')
    x, y = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
    height, width = image.shape[:2]
    valid = np.isfinite(x) & np.isfinite(y) & (x >= 0) & (x <= width - 1) & (y >= 0) & (y <= height - 1)
    safe_x, safe_y = np.where(valid, x, 0), np.where(valid, y, 0)
    x0, y0 = np.floor(safe_x).astype(int), np.floor(safe_y).astype(int)
    x1, y1 = np.minimum(x0 + 1, width - 1), np.minimum(y0 + 1, height - 1)
    dx, dy = safe_x - x0, safe_y - y0
    if image.ndim == 3:
        dx, dy = dx[..., None], dy[..., None]
    values = ((1 - dx) * (1 - dy) * image[y0, x0] + dx * (1 - dy) * image[y0, x1]
              + (1 - dx) * dy * image[y1, x0] + dx * dy * image[y1, x1])
    mask = valid[..., None] if image.ndim == 3 else valid
    return np.where(mask, values, 0), valid

# %%
patch = np.array([[0., 10.], [20., 30.]])
centre, _ = bilinear_sample(patch, .5, .5)
edge, _ = bilinear_sample(patch, 1., 1.)
assert np.isclose(centre, 15.) and np.isclose(edge, 30.)
print(f'Hand-check: centre = {centre}; bottom-right edge = {edge}')
# These coordinates and matrix were supplied in the original lab.
lab_points = np.array([[446, 499], [383, 590], [296, 499], [282, 511], [401, 508]])
lab_H = np.array([[1.6011, .0277, -393.5701], [.3242, 1.5119, -228.8918], [.0009, .0002, 1.]])
print('Lab point projection, computed rather than hardcoded:\n', np.round(map_points(lab_points, lab_H), 3))

# %% [markdown]
# ## 4. Warp into a shared canvas and blend
# The canvas uses the left view's pixel coordinates. Sample the right view through H, then combine the valid pixels from both views.
#
# For overlap pixels, the right-view weight increases linearly across a chosen seam. A zero-width blend gives a hard join. Missing pixels stay black; valid black source pixels are not treated as missing.
#
# To keep this educational pipeline simple, the viewport, seam and top crop are **manually chosen for this photo pair**. It is not an automatic panorama cropper. The original brightness step multiplied by 1, so it did not correct exposure; it has been removed. No exposure compensation is claimed here.

# %% core
def stitch(left, right, H, canvas_size, seam, blend_width=50):
    """Return RGB panorama and coverage mask. canvas_size is (width, height)."""
    width, height = canvas_size
    if (not isinstance(width, (int, np.integer)) or not isinstance(height, (int, np.integer))
            or width <= 0 or height <= 0 or blend_width < 0):
        raise ValueError('Canvas dimensions must be positive integers; blend width must be non-negative.')
    H = np.asarray(H, dtype=float)
    if H.shape != (3, 3) or not np.isfinite(H).all() or np.linalg.matrix_rank(H) < 3:
        raise ValueError('Expected a finite, non-singular 3x3 homography.')
    y, x = np.indices((height, width), dtype=float)
    denominator = H[2, 0] * x + H[2, 1] * y + H[2, 2]
    denominator = np.where(np.abs(denominator) > 1e-10, denominator, np.nan)
    right_x = (H[0, 0] * x + H[0, 1] * y + H[0, 2]) / denominator
    right_y = (H[1, 0] * x + H[1, 1] * y + H[1, 2]) / denominator
    warped_right, right_valid = bilinear_sample(right, right_x, right_y)
    canvas_left, left_valid = bilinear_sample(left, x, y)
    if blend_width == 0:
        weight = (x >= seam).astype(float)
    else:
        weight = np.clip((x - seam) / blend_width, 0, 1)
    weight = np.where(left_valid & right_valid, weight, right_valid.astype(float))
    result = canvas_left * (1 - weight[..., None]) + warped_right * weight[..., None]
    return result, left_valid | right_valid

# %%
CANVAS = (1200, left.shape[0])
SEAM = 750
BLEND_WIDTH = 50
TOP_CROP = 50  # display crop only; uncropped output is saved too
hard, coverage = stitch(left, right, H, CANVAS, SEAM, blend_width=0)
blended, _ = stitch(left, right, H, CANVAS, SEAM, blend_width=BLEND_WIDTH)
plt.imsave(FIGURES / 'stitching_uncropped.png', blended)
plt.imsave(FIGURES / 'stitching_panorama.png', blended[TOP_CROP:])
fig, axes = plt.subplots(2, 1, figsize=(12, 10))
for ax, image, title in zip(axes, [hard, blended], ['Hard seam', '50-pixel linear blend']):
    ax.imshow(image[TOP_CROP:])
    ax.axvline(SEAM, color='#df8137', ls='--', lw=.8, label='Blend starts')
    ax.set_title(title + ' · same manually chosen viewport')
    ax.axis('off')
fig.tight_layout()
fig.savefig(FIGURES / 'stitching_comparison.png', bbox_inches='tight')
plt.show()
diagnostics['visible_coverage_fraction'] = float(coverage[TOP_CROP:].mean())
(FIGURES / 'stitching_metrics.json').write_text(json.dumps(diagnostics, indent=2))
print(f"Coverage within the displayed viewport: {diagnostics['visible_coverage_fraction']:.2%}")

# %% [markdown]
# ## Interpretation and limits
# The inlier count and reprojection error above describe agreement between matched features and the estimated H. They are not an independent ground-truth accuracy score: RANSAC selected these same points to fit the model.
#
# Linear blending softens an intensity discontinuity but does not repair incorrect geometry. Nearby objects at different depths, moving objects, exposure changes and parallax can still create double edges or visible seams. A single homography works best for approximately planar scenes or camera rotation about a common centre.
#
# The photo pair demonstrates the pipeline; it does not establish reliability on arbitrary images. Feature detection, matching and homography fitting are library operations. The interpolation, output-to-source mapping and seam blending are implemented explicitly in NumPy.
#
# **Next experiment:** use a second, more difficult pair and compare seam quality at different positions. Automatic canvas bounds, exposure correction and multiband blending would be future work, not features of this version.

"""Small numerical checks against known answers, not screenshot comparisons."""
import importlib.util
from pathlib import Path
import unittest
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('builder', ROOT / 'scripts/build_notebooks.py')
builder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(builder)


def load_core(name):
    namespace = {'np': np, 'cv2': cv2}
    for cell in builder.cells_from_source(ROOT / 'notebook_sources' / f'{name}.py'):
        if 'core' in cell['metadata'].get('tags', []):
            exec(cell['source'], namespace)
    return namespace


ST = load_core('image_stitching')
KM = load_core('kmeans_clustering')


class StitchingTests(unittest.TestCase):
    def test_bilinear_values_edges_and_invalid_coordinates(self):
        patch = np.array([[0., 10.], [20., 30.]])
        values, valid = ST['bilinear_sample'](patch, [.5, 1., -1., np.nan], [.5, 1., 0., 0.])
        np.testing.assert_allclose(values, [15., 30., 0., 0.])
        np.testing.assert_array_equal(valid, [True, True, False, False])

    def test_rgb_sampling(self):
        patch = np.zeros((2, 2, 3))
        patch[0, 0] = [1., 0., 0.]
        values, valid = ST['bilinear_sample'](patch, .5, .5)
        np.testing.assert_allclose(values, [.25, 0., 0.])
        self.assertTrue(valid)

    def test_identity_warp_includes_last_row_and_black_pixels(self):
        image = np.random.default_rng(4).random((3, 4, 3))
        image[1, 2] = 0
        stitched, valid = ST['stitch'](image, image, np.eye(3), (4, 3), 1, 2)
        np.testing.assert_allclose(stitched, image)
        self.assertTrue(valid.all())

    def test_translation_direction_and_coverage(self):
        # The right view begins two pixels to the right in left coordinates.
        left, right = np.zeros((2, 3, 3)), np.ones((2, 3, 3))
        H = np.array([[1., 0., -2.], [0., 1., 0.], [0., 0., 1.]])
        stitched, valid = ST['stitch'](left, right, H, (6, 2), 2, 0)
        np.testing.assert_allclose(stitched[:, :2], 0)
        np.testing.assert_allclose(stitched[:, 2:5], 1)
        self.assertTrue(valid[:, :5].all())
        self.assertFalse(valid[:, 5].any())

    def test_linear_blend_at_midpoint(self):
        stitched, _ = ST['stitch'](np.zeros((2, 5, 3)), np.ones((2, 5, 3)), np.eye(3), (5, 2), 1, 2)
        np.testing.assert_allclose(stitched[:, 2], .5)

    def test_projection_and_rejection(self):
        np.testing.assert_allclose(ST['map_points']([[1., 2.]], np.diag([2., 2., 1.])), [[2., 4.]])
        with self.assertRaises(ValueError):
            ST['map_points']([[1., 2.]], np.zeros((3, 3)))
        with self.assertRaises(ValueError):
            ST['estimate_homography'](np.zeros((40, 40, 3)), np.zeros((40, 40, 3)))
        with self.assertRaises(FileNotFoundError):
            ST['read_rgb']('/nonexistent-coursework-fixture.jpg')


class KmeansTests(unittest.TestCase):
    def test_two_colours_reconstruct_exactly(self):
        image = np.array([[[1., 0., 0.], [0., 0., 1.]], [[1., 0., 0.], [0., 0., 1.]]])
        losses, labels, output = KM['kmeans'](image, K=2)
        self.assertAlmostEqual(losses[-1], 0.)
        np.testing.assert_allclose(output, image)
        self.assertEqual(len(np.unique(labels)), 2)

    def test_loss_and_returned_means_agree(self):
        features = np.random.default_rng(8).normal(size=(50, 5))
        losses, labels, centres = KM['lloyd_kmeans'](features, K=5, iters=15)
        self.assertTrue(np.all(np.diff(losses) <= 1e-10))
        self.assertAlmostEqual(losses[-1], np.sum((features - centres[labels]) ** 2))
        for k in np.unique(labels):
            np.testing.assert_allclose(centres[k], features[labels == k].mean(axis=0))

    def test_batching_does_not_change_assignments(self):
        features = np.random.default_rng(2).random((37, 3))
        small = KM['lloyd_kmeans'](features, K=4, batch_size=3)
        large = KM['lloyd_kmeans'](features, K=4, batch_size=100)
        for a, b in zip(small, large):
            np.testing.assert_allclose(a, b)

    def test_constant_image_empty_clusters_are_finite(self):
        losses, _, output = KM['kmeans'](np.ones((3, 3, 3)), K=5)
        self.assertTrue(np.isfinite(losses).all())
        np.testing.assert_allclose(output, 1.)

    def test_invalid_arguments(self):
        image = np.zeros((2, 2, 3))
        for kwargs in [{'K': 0}, {'K': 5}, {'iters': 0}, {'batch_size': 0}, {'K': 1.5}, {'spatial_weight': -1}]:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                KM['kmeans'](image, **kwargs)
        with self.assertRaises(ValueError):
            KM['kmeans'](np.ones((2, 2, 3)) * np.nan)

    def test_normalised_coordinates_have_resolution_independent_endpoints(self):
        for shape in [(3, 4, 3), (6, 8, 3)]:
            features = KM['image_features'](np.zeros(shape), spatial_weight=2.)
            np.testing.assert_allclose(features[0, 3:], [0, 0])
            np.testing.assert_allclose(features[-1, 3:], [2, 2])

    def test_does_not_reset_global_rng(self):
        np.random.seed(71)
        expected = np.random.random(4)
        np.random.seed(71)
        KM['kmeans'](np.zeros((3, 3, 3)), K=2)
        np.testing.assert_array_equal(np.random.random(4), expected)

    def test_disconnected_cluster_counterexample(self):
        y, x = np.indices((16, 16))
        image = np.repeat((((y % 3 == 1) & (x % 3 == 1)).astype(float))[..., None], 3, axis=2)
        _, labels, _ = KM['kmeans'](image, K=2, spatial_weight=.001)
        counts = [cv2.connectedComponents((labels == k).astype(np.uint8), connectivity=4)[0] - 1 for k in np.unique(labels)]
        self.assertGreater(max(counts), 1)

    def test_cluster_bounding_boxes(self):
        labels = np.array([[0, 1, 0], [1, 1, 0]])
        self.assertEqual(KM['cluster_boxes'](labels), [(0, 0, 0, 2, 1), (1, 0, 0, 1, 1)])


if __name__ == '__main__':
    unittest.main(verbosity=2)

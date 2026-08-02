import unittest
import numpy as np
from glyph import Glyph
from blocks import split_to_blocks, reconstruct_from_blocks
from metrics import HammingMetric, WeightedPaletteMetric
from trainer import KMeansTrainer, KMedoidsTrainer
from cli import parse_cost_matrix

class TestGlyph(unittest.TestCase):
    def test_glyph_creation_and_complexity(self) -> None:
        # Create a simple 8x4 checkerboard pattern with colors 0 and 1
        bitmap = np.zeros((8, 4), dtype=np.uint8)
        bitmap[::2, ::2] = 1
        bitmap[1::2, 1::2] = 1
        
        glyph = Glyph(bitmap=bitmap)
        
        # Check shape and types
        self.assertEqual(glyph.bitmap.shape, (8, 4))
        self.assertEqual(glyph.bitmap.dtype, np.uint8)
        
        # Check histogram: 16 zeros and 16 ones
        np.testing.assert_array_equal(glyph.histogram, [16, 16, 0, 0])
        
        # Check complexity:
        # Each row has 3 transitions. 8 rows * 3 = 24 horizontal transitions.
        # Each col has 7 transitions. 4 cols * 7 = 28 vertical transitions.
        # Total = 52 complexity.
        self.assertEqual(glyph.complexity, 52.0)
        
        # Check edge map: checkerboard has transitions at all pixels
        # Since every pixel differs from its neighbors, edge map should be all 1s
        np.testing.assert_array_equal(glyph.edge_map, np.ones((8, 4), dtype=np.uint8))

    def test_glyph_validation(self) -> None:
        # Invalid shape
        with self.assertRaises(ValueError):
            Glyph(bitmap=np.zeros((7, 4), dtype=np.uint8))
            
        # Invalid palette indices
        invalid_bitmap = np.zeros((8, 4), dtype=np.uint8)
        invalid_bitmap[0, 0] = 4
        with self.assertRaises(ValueError):
            Glyph(bitmap=invalid_bitmap)

    def test_glyph_palette_size_2(self) -> None:
        bitmap = np.zeros((8, 8), dtype=np.uint8)
        bitmap[:, ::2] = 1

        glyph = Glyph(bitmap=bitmap, palette_size=2)
        self.assertEqual(glyph.bitmap.shape, (8, 8))
        np.testing.assert_array_equal(glyph.histogram, [32, 32])

        invalid_bitmap = np.zeros((8, 8), dtype=np.uint8)
        invalid_bitmap[0, 0] = 2
        with self.assertRaises(ValueError):
            Glyph(bitmap=invalid_bitmap, palette_size=2)

class TestBlocks(unittest.TestCase):
    def test_split_and_reconstruct(self) -> None:
        # Create a mock 16x8 image
        image = np.arange(128, dtype=np.uint8).reshape(16, 8) % 4
        
        # Split to blocks (16x8 -> 2 rows, 2 cols of blocks = 4 blocks total)
        blocks = split_to_blocks(image)
        self.assertEqual(blocks.shape, (4, 8, 4))
        
        # Reconstruct
        recon = reconstruct_from_blocks(blocks, (16, 8))
        np.testing.assert_array_equal(image, recon)
        
    def test_split_invalid_dimensions(self) -> None:
        with self.assertRaises(ValueError):
            split_to_blocks(np.zeros((15, 8), dtype=np.uint8))
        with self.assertRaises(ValueError):
            split_to_blocks(np.zeros((16, 7), dtype=np.uint8))

    def test_split_and_reconstruct_antic2(self) -> None:
        image = np.arange(128, dtype=np.uint8).reshape(16, 8) % 2
        blocks = split_to_blocks(image, block_width=8)
        self.assertEqual(blocks.shape, (2, 8, 8))

        recon = reconstruct_from_blocks(blocks, (16, 8), block_width=8)
        np.testing.assert_array_equal(image, recon)

class TestMetrics(unittest.TestCase):
    def test_hamming_metric(self) -> None:
        metric = HammingMetric()
        a = np.zeros((8, 4), dtype=np.uint8)
        b = np.zeros((8, 4), dtype=np.uint8)
        b[0, 0] = 1
        b[1, 1] = 2
        
        self.assertEqual(metric.compute_distance(a, b), 2.0)
        
        # Batch test
        blocks = np.array([a, b]) # (2, 8, 4)
        centroids = np.array([a]) # (1, 8, 4)
        dists = metric.compute_distances_batch(blocks, centroids)
        self.assertEqual(dists.shape, (2, 1))
        np.testing.assert_array_equal(dists, [[0.0], [2.0]])

    def test_weighted_palette_metric(self) -> None:
        # Distance cost matrix
        cost = np.array([
            [0, 1, 2, 3],
            [1, 0, 1, 2],
            [2, 1, 0, 1],
            [3, 2, 1, 0]
        ], dtype=float)
        
        metric = WeightedPaletteMetric(cost)
        
        a = np.zeros((8, 4), dtype=np.uint8)
        b = np.zeros((8, 4), dtype=np.uint8)
        b[0, 0] = 3
        
        # Cost between 0 and 3 is 3.0
        self.assertEqual(metric.compute_distance(a, b), 3.0)
        
        # Batch test
        blocks = np.array([a, b])
        centroids = np.array([a, b])
        dists = metric.compute_distances_batch(blocks, centroids)
        self.assertEqual(dists.shape, (2, 2))
        np.testing.assert_array_equal(dists, [
            [0.0, 3.0],
            [3.0, 0.0]
        ])

    def test_weighted_palette_metric_2x2(self) -> None:
        cost = np.array([
            [0, 2],
            [2, 0],
        ], dtype=float)
        metric = WeightedPaletteMetric(cost)

        a = np.zeros((8, 8), dtype=np.uint8)
        b = np.ones((8, 8), dtype=np.uint8)
        self.assertEqual(metric.compute_distance(a, b), 128.0)


class TestCliParsing(unittest.TestCase):
    def test_parse_cost_matrix_square(self) -> None:
        parsed = parse_cost_matrix("0,1;1,0")
        np.testing.assert_array_equal(parsed, np.array([[0.0, 1.0], [1.0, 0.0]]))

class TestTrainers(unittest.TestCase):
    def test_kmeans_trainer(self) -> None:
        np.random.seed(42)
        metric = HammingMetric()
        trainer = KMeansTrainer(metric, max_iters=5)
        
        # Create a set of blocks of 3 classes
        class_0 = np.zeros((8, 4), dtype=np.uint8)
        class_1 = np.ones((8, 4), dtype=np.uint8)
        class_2 = np.ones((8, 4), dtype=np.uint8) * 2
        
        blocks = np.array([class_0, class_0, class_1, class_1, class_2, class_2])
        
        # Train for 3 glyphs with explicit initial centroids
        init_centroids = np.array([class_0, class_1, class_2])
        glyphs, labels, iterations = trainer.train(blocks, 3, init_centroids=init_centroids)
        
        self.assertEqual(len(glyphs), 3)
        self.assertEqual(labels.shape, (6,))
        self.assertTrue(iterations > 0)
        
        # Check that blocks of the same class were clustered together
        self.assertEqual(labels[0], labels[1])
        self.assertEqual(labels[2], labels[3])
        self.assertEqual(labels[4], labels[5])
        self.assertNotEqual(labels[0], labels[2])
        self.assertNotEqual(labels[0], labels[4])
        self.assertNotEqual(labels[2], labels[4])

    def test_kmedoids_trainer(self) -> None:
        np.random.seed(42)
        metric = HammingMetric()
        trainer = KMedoidsTrainer(metric, max_iters=5)
        
        class_0 = np.zeros((8, 4), dtype=np.uint8)
        class_1 = np.ones((8, 4), dtype=np.uint8)
        
        blocks = np.array([class_0, class_0, class_1, class_1])
        
        glyphs, labels, iterations = trainer.train(blocks, 2)
        
        self.assertEqual(len(glyphs), 2)
        self.assertEqual(labels.shape, (4,))
        
        # Medoids must be exact blocks from the dataset
        for g in glyphs:
            is_class_0 = np.array_equal(g.bitmap, class_0)
            is_class_1 = np.array_equal(g.bitmap, class_1)
            self.assertTrue(is_class_0 or is_class_1)

if __name__ == "__main__":
    unittest.main()

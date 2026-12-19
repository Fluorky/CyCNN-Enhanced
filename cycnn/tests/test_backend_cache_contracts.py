"""Pure NumPy tests runnable without PyTorch, OpenCV or CUDA."""
import unittest

import numpy as np

from cache_identity import array_digest, cache_identity
from models.legacy_workspace import workspace_elements


class CacheIdentityTests(unittest.TestCase):
    def setUp(self):
        self.data = np.arange(2*4*4*3, dtype=np.uint8).reshape(2, 4, 4, 3)
        self.targets = [0, 1]

    def key(self, data=None, targets=None, metadata=None):
        return cache_identity(
            self.data if data is None else data,
            self.targets if targets is None else targets,
            {"type": "linearpolar", "mean": [0.1, 0.2, 0.3]} if metadata is None else metadata,
        )

    def test_copy_and_memory_layout(self):
        self.assertEqual(self.key(), self.key(np.asfortranarray(self.data)))
        self.assertEqual(self.key(), self.key(self.data.copy()))

    def test_changed_pixel(self):
        changed = self.data.copy()
        changed[0, 0, 0, 0] += 1
        self.assertNotEqual(self.key(), self.key(changed))

    def test_changed_labels_and_order(self):
        self.assertNotEqual(self.key(), self.key(targets=[1, 0]))
        self.assertNotEqual(self.key(), self.key(self.data[::-1], [1, 0]))

    def test_changed_metadata(self):
        self.assertNotEqual(self.key(), self.key(metadata={"type": "logpolar"}))
        self.assertEqual(self.key(metadata={"x": 1, "y": 2}), self.key(metadata={"y": 2, "x": 1}))

    def test_digest_includes_dtype_and_shape(self):
        a = np.arange(12, dtype=np.uint8)
        self.assertNotEqual(array_digest(a), array_digest(a.reshape(3, 4)))
        self.assertNotEqual(array_digest(a), array_digest(a.astype(np.int8)))

    def test_invalid_source(self):
        for data, labels in [(self.data[:0], []), (self.data.astype(float), [0, 1]),
                             (self.data, [0]), (self.data, [0, 1.5]),
                             (self.data, [0, -1]), (self.data[..., :1], [0, 1])]:
            with self.subTest(data=data.shape, labels=labels), self.assertRaises(ValueError):
                self.key(data, labels)


class LegacyWorkspaceTests(unittest.TestCase):
    def test_original_winograd_layout(self):
        # n=2,c=16,k=16,8x8 tiles; filter flip is additional.
        self.assertEqual(workspace_elements((2,16,32,32), (16,16,3,3), 1, 1, 1),
                         36*16*2*64*2 + 36*16*16 + 9*16*16)

    def test_small_winograd_layout(self):
        # Aligned element offsets, including the 2x2 weight-gradient branch.
        self.assertEqual(workspace_elements((1,1,2,2), (1,1,3,3), 1, 1, 1), 153)

    def test_typical_path(self):
        self.assertEqual(workspace_elements((2,16,32,32), (32,16,3,3), 2, 1, 1), 1)

    def test_reject_winograd_non_square_and_padding(self):
        for shape, padding in [((1,3,16,32),1), ((1,3,32,32),0)]:
            with self.assertRaisesRegex(ValueError, "Winograd"):
                workspace_elements(shape, (16,3,3,3), 1, padding, 1)

    def test_workspace_limit(self):
        with self.assertRaisesRegex(ValueError, "workspace limit"):
            workspace_elements((512,64,96,96), (64,64,3,3), 1, 1, 1)

    def test_index_limit(self):
        with self.assertRaisesRegex(ValueError, "index limit"):
            workspace_elements((1,1,65536,65536), (1,1,3,3), 1, 1, 1)

    def test_invalid_channels_and_empty_output(self):
        for shape, weight in [((1,3,8,8),(2,2,3,3)), ((1,1,1,1),(1,1,5,5))]:
            with self.assertRaises(ValueError):
                workspace_elements(shape, weight, 1, 0, 1)


if __name__ == "__main__":
    unittest.main()

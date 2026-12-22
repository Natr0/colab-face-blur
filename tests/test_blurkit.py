import unittest

import numpy as np

from blurkit import (
    blur_faces,
    box_blur,
    expand_box,
    feather_mask,
    gaussian_blur,
    pixelate,
)


def scene():
    """96x96 gradient background with a high-contrast 'face' in the centre."""
    rng = np.random.default_rng(0)
    height = width = 96
    ramp = np.linspace(40, 80, width, dtype=np.float32)
    image = np.repeat(ramp[None, :, None], height, axis=0)
    image = np.repeat(image, 3, axis=2)
    noise = rng.integers(0, 2, size=(32, 32, 3), dtype=np.uint8) * 255
    image[32:64, 32:64] = noise
    return np.clip(np.rint(image), 0, 255).astype(np.uint8)


class ExpandBoxTests(unittest.TestCase):
    def test_expands_by_fraction_of_size(self):
        self.assertEqual(expand_box((10, 20, 30, 40), margin=0.5), (0.0, 10.0, 40.0, 50.0))
        self.assertEqual(expand_box((10, 20, 30, 40), margin=0.0), (10.0, 20.0, 30.0, 40.0))

    def test_clamps_to_image(self):
        self.assertEqual(expand_box((1, 1, 5, 5), margin=1.0, width=10, height=10), (0.0, 0.0, 9.0, 9.0))
        self.assertEqual(expand_box((1, 1, 5, 5), margin=1.0), (-3.0, -3.0, 9.0, 9.0))

    def test_reversed_box_is_normalised(self):
        self.assertEqual(expand_box((30, 40, 10, 20), margin=0.0), (10.0, 20.0, 30.0, 40.0))

    def test_wrong_length_raises(self):
        with self.assertRaises(ValueError):
            expand_box((1, 2, 3))


class BlurTests(unittest.TestCase):
    def test_box_blur_keeps_uniform_image(self):
        image = np.full((12, 12, 3), 77, dtype=np.uint8)
        out = box_blur(image, 2)
        self.assertEqual(out.dtype, np.uint8)
        self.assertEqual(out.shape, image.shape)
        np.testing.assert_array_equal(out, image)

    def test_box_blur_averages_a_small_patch(self):
        image = np.zeros((5, 5, 3), dtype=np.uint8)
        image[2, 2] = 255
        out = box_blur(image, 1)
        # 3x3 window around the centre averages 255/9 = 28.33 -> 28
        self.assertEqual(tuple(out[2, 2]), (28, 28, 28))
        self.assertEqual(tuple(out[2, 3]), (28, 28, 28))
        self.assertEqual(tuple(out[0, 0]), (0, 0, 0))
        self.assertEqual(tuple(out[2, 4]), (0, 0, 0))

    def test_grayscale_is_supported(self):
        image = np.zeros((5, 5), dtype=np.uint8)
        image[2, 2] = 255
        out = box_blur(image, 1)
        self.assertEqual(out.shape, (5, 5))
        self.assertEqual(int(out[2, 2]), 28)

    def test_radius_zero_returns_copy(self):
        image = scene()
        out = gaussian_blur(image, 0)
        np.testing.assert_array_equal(out, image)
        self.assertIsNot(out, image)

    def test_gaussian_spreads_an_impulse_and_reduces_noise(self):
        impulse = np.zeros((21, 21, 3), dtype=np.uint8)
        impulse[10, 10] = 255
        spread = gaussian_blur(impulse, 4)
        self.assertLess(int(spread[10, 10, 0]), 255)
        self.assertGreater(int(spread[10, 10, 0]), 0)
        self.assertGreater(int(spread[10, 11, 0]), 0)
        self.assertEqual(int(spread[0, 0, 0]), 0)

        image = scene()
        blurred = gaussian_blur(image, 8)
        core = (slice(40, 56), slice(40, 56))
        self.assertLess(float(blurred[core].std()), float(image[core].std()) * 0.3)
        # the smooth background changes at most slightly at the border
        self.assertLessEqual(abs(int(blurred[0, 0, 0]) - int(image[0, 0, 0])), 2)

    def test_invalid_arguments(self):
        image = np.zeros((4, 4, 3), dtype=np.uint8)
        with self.assertRaises(ValueError):
            box_blur(image, -1)
        with self.assertRaises(ValueError):
            gaussian_blur(image, 2, passes=0)
        with self.assertRaises(ValueError):
            box_blur(np.zeros((4, 4, 2)), 1)
        with self.assertRaises(ValueError):
            box_blur(np.zeros((4,)), 1)


class PixelateTests(unittest.TestCase):
    def test_blocks_become_uniform(self):
        image = np.zeros((8, 8, 3), dtype=np.uint8)
        image[:4, :4] = 200
        image[4:, 4:] = 100
        image[0, 0] = 0  # one outlier inside the first block
        out = pixelate(image, block=4)
        block = out[:4, :4].reshape(-1, 3)
        self.assertTrue(np.all(block == block[0]))
        self.assertEqual(tuple(out[4, 4]), (100, 100, 100))
        # 15 pixels at 200 and one at 0 -> mean 187.5 -> 188
        self.assertEqual(tuple(out[0, 0]), (188, 188, 188))
        self.assertEqual(tuple(out[3, 3]), (188, 188, 188))

    def test_partial_blocks_and_errors(self):
        image = np.full((5, 5, 3), 90, dtype=np.uint8)
        out = pixelate(image, block=2)
        np.testing.assert_array_equal(out, image)
        with self.assertRaises(ValueError):
            pixelate(image, block=0)


class FeatherMaskTests(unittest.TestCase):
    def test_ellipse_mask_values(self):
        mask = feather_mask(41, 41, feather=0.2)
        self.assertEqual(mask.shape, (41, 41))
        self.assertEqual(mask.dtype, np.float32)
        self.assertAlmostEqual(float(mask[20, 20]), 1.0, places=6)
        self.assertEqual(float(mask[20, 36]), 1.0)   # inside the solid core
        self.assertGreater(float(mask[20, 38]), 0.0)
        self.assertLess(float(mask[20, 38]), 1.0)
        self.assertEqual(float(mask[0, 0]), 0.0)     # corner outside the ellipse
        self.assertLess(float(mask[0, 20]), 0.1)     # top edge is almost faded out
        self.assertTrue(np.all(mask >= 0.0) and np.all(mask <= 1.0))

    def test_rect_mask_covers_more_than_ellipse(self):
        ellipse = feather_mask(41, 41, feather=0.2, shape="ellipse")
        rect = feather_mask(41, 41, feather=0.2, shape="rect")
        self.assertGreater(float(rect.sum()), float(ellipse.sum()))
        self.assertAlmostEqual(float(rect[20, 20]), 1.0, places=6)
        self.assertGreater(float(rect[0, 0]), float(ellipse[0, 0]))
        self.assertLess(float(rect[0, 0]), 1.0)

    def test_hard_mask(self):
        mask = feather_mask(11, 11, feather=0.0)
        self.assertTrue(set(np.unique(mask)) <= {0.0, 1.0})
        self.assertEqual(float(mask[5, 5]), 1.0)
        self.assertEqual(float(mask[0, 0]), 0.0)
        rect = feather_mask(11, 11, feather=0.0, shape="rect")
        self.assertEqual(float(rect[0, 0]), 1.0)

    def test_radial_monotonicity(self):
        mask = feather_mask(31, 31, feather=0.4)
        row = mask[15, 15:]
        self.assertTrue(np.all(np.diff(row) <= 1e-6))

    def test_invalid_arguments(self):
        with self.assertRaises(ValueError):
            feather_mask(0, 10)
        with self.assertRaises(ValueError):
            feather_mask(10, 10, feather=1.0)
        with self.assertRaises(ValueError):
            feather_mask(10, 10, feather=-0.1)
        with self.assertRaises(ValueError):
            feather_mask(10, 10, shape="triangle")


class BlurFacesTests(unittest.TestCase):
    def test_blur_obscures_face_and_leaves_background(self):
        image = scene()
        out = blur_faces(image, [(32, 32, 64, 64)], mode="blur", margin=0.3, strength=0.2)

        self.assertEqual(out.shape, image.shape)
        self.assertEqual(out.dtype, np.uint8)
        self.assertIsNot(out, image)
        core = (slice(40, 56), slice(40, 56))
        self.assertLess(float(out[core].std()), float(image[core].std()) * 0.35)
        # far from the expanded box: untouched
        np.testing.assert_array_equal(out[0:15, 0:15], image[0:15, 0:15])
        np.testing.assert_array_equal(out[80:96, 80:96], image[80:96, 80:96])

    def test_black_mode_fills_the_mask_core(self):
        image = scene()
        out = blur_faces(image, [(32, 32, 64, 64)], mode="black", margin=0.2)
        self.assertEqual(tuple(out[48, 48]), (0, 0, 0))
        self.assertEqual(tuple(out[38, 48]), (0, 0, 0))
        # inside the expanded box corner (mask ~ 0) the original remains
        self.assertEqual(tuple(out[0, 0]), tuple(image[0, 0]))

    def test_pixelate_mode_reduces_colours_in_the_core(self):
        image = scene()
        out = blur_faces(image, [(32, 32, 64, 64)], mode="pixelate", margin=0.2, pixel_block=6)
        core = out[42:54, 42:54].reshape(-1, 3)
        unique = len(np.unique(core, axis=0))
        self.assertLess(unique, 20)
        np.testing.assert_array_equal(out[0:10, 0:10], image[0:10, 0:10])

    def test_rect_shape_and_feather_zero(self):
        image = scene()
        out = blur_faces(image, [(40, 40, 60, 60)], mode="black", margin=0.0, shape="rect", feather=0.0)
        self.assertEqual(tuple(out[40, 40]), (0, 0, 0))
        self.assertEqual(tuple(out[59, 59]), (0, 0, 0))
        self.assertEqual(tuple(out[39, 39]), tuple(image[39, 39]))

    def test_multiple_boxes_and_empty_boxes(self):
        image = scene()
        out = blur_faces(image, [(32, 32, 64, 64), (70, 70, 90, 90)], mode="black", margin=0.1)
        self.assertEqual(tuple(out[48, 48]), (0, 0, 0))
        self.assertEqual(tuple(out[80, 80]), (0, 0, 0))

        unchanged = blur_faces(image, [], mode="blur")
        np.testing.assert_array_equal(unchanged, image)
        unchanged_none = blur_faces(image, None, mode="blur")
        np.testing.assert_array_equal(unchanged_none, image)

    def test_boxes_outside_or_degenerate_are_ignored(self):
        image = scene()
        out = blur_faces(image, [(-100, -100, -50, -50), (500, 500, 600, 600), (10, 10, 10, 10)], mode="black")
        np.testing.assert_array_equal(out, image)

    def test_float_image_is_accepted_and_invalid_mode_raises(self):
        image = scene().astype(np.float32)
        out = blur_faces(image, [(32, 32, 64, 64)], mode="black", margin=0.1)
        self.assertEqual(out.dtype, np.uint8)
        self.assertEqual(tuple(out[48, 48]), (0, 0, 0))
        with self.assertRaises(ValueError):
            blur_faces(scene(), [(32, 32, 64, 64)], mode="swirl")
        with self.assertRaises(ValueError):
            blur_faces(np.zeros((10, 10)), [(1, 1, 5, 5)])


if __name__ == "__main__":
    unittest.main()

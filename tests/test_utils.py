"""Tests of the algorithms in src/utils on small synthetic images (no GUI)."""
import numpy as np
import pytest

from src.utils import borders_utils as bu
from src.utils import filter_utils as fu
from src.utils import image_utils as iu
from src.utils import mask_utils as mu
from src.utils import sift_utils as su
from src.utils import threshold_utils as tu


def white_square(size=40, start=10, end=30):
    img = np.zeros((size, size), dtype=np.uint8)
    img[start:end, start:end] = 255
    return img


def marked(img_rgb):
    """Pixels painted pure red by the detectors."""
    return (img_rgb[:, :, 0] == 255) & (img_rgb[:, :, 1] == 0) & (img_rgb[:, :, 2] == 0)


# Harris

def test_harris_finds_the_square_corners_and_not_its_sides():
    corners = marked(bu.harris(white_square(), 50))
    for corner in [(10, 10), (10, 29), (29, 10), (29, 29)]:
        i, j = corner
        assert corners[i - 3:i + 4, j - 3:j + 4].any(), corner
    for side in [(10, 20), (29, 20), (20, 10), (20, 29), (20, 20)]:
        assert not corners[side], side


@pytest.mark.parametrize('rising', [True, False])
def test_harris_does_not_mark_a_diagonal_edge(rising):
    i, j = np.indices((40, 40))
    # Both diagonals: before the fix, Ix*Iy < 0 was clipped to 0 and made the edge look like a corner
    edge = (i + j > 39) if rising else (i > j)
    img = np.where(edge, 255, 0).astype(np.uint8)
    corners = marked(bu.harris(img, 50))
    assert not corners[8:32, 8:32].any()


# Canny

def test_canny_keeps_one_pixel_per_row_on_a_blurred_edge():
    row = np.cumsum([0, 0, 0, 10, 30, 60, 50, 40, 30, 20, 10, 0, 0, 0])
    img = np.tile(row, (12, 1)).astype(np.uint8)
    edges = bu.canny(img, 1, 2)
    for i in range(12):
        assert np.count_nonzero(edges[i]) == 1, edges[i]


def test_canny_keeps_a_sharp_step_edge():
    img = np.zeros((12, 20), dtype=np.uint8)
    img[:, 10:] = 255
    edges = bu.canny(img, 10, 50)
    assert [int(np.count_nonzero(edges[i])) for i in range(12)] == [1] * 12


def test_canny_hysteresis_keeps_weak_pixels_only_when_connected():
    img = white_square()
    # Strong threshold above every edge: nothing is kept
    assert np.count_nonzero(bu.canny(img, 10, 300)) == 0
    assert np.count_nonzero(bu.canny(img, 10, 50)) > 0


# Laplacian and LoG

@pytest.mark.parametrize('horizontal', [True, False])
def test_zero_crossings_find_horizontal_and_vertical_edges(horizontal):
    img = np.zeros((20, 20), dtype=np.uint8)
    img[10:, :] = 255
    if not horizontal:
        img = img.T.copy()
    assert np.count_nonzero(mu.laplacian_detector(img, 0)) > 0
    assert np.count_nonzero(mu.laplacian_o_gauss_detector(img, 1, 0)) > 0


def test_zero_crossings_ignore_a_flat_image():
    flat = np.full((10, 10), 128, dtype=np.uint8)
    assert np.count_nonzero(mu.laplacian_detector(flat, 0)) == 0


# Gaussian

def test_gaussian_mask_is_in_pixel_units():
    mask = mu.gaussian_mask(2)
    expected = np.exp(-np.arange(-2, 3) ** 2 / 8)
    np.testing.assert_allclose(mask[2] / mask.max(), expected)


def test_gaussian_mask_side_is_odd():
    assert mu.gaussian_mask(1.5).shape == (5, 5)
    assert mu.gaussian_mask(1).shape == (3, 3)


def test_gaussian_filter_keeps_a_constant_image():
    img = np.full((10, 10), 90, dtype=np.uint8)
    assert np.all(np.abs(mu.gaussian_filter(img, 2).astype(int) - 90) <= 1)


# Diffusion and bilateral

@pytest.mark.parametrize('t', [1, 2, 5])
def test_isotropic_diffusion_keeps_brightness(t):
    img = np.full((20, 20), 200, dtype=np.uint8)
    assert np.all(fu.isotropic_dif(img, t) == 200)


def test_isotropic_diffusion_rejects_non_integer_t():
    with pytest.raises(ValueError):
        fu.isotropic_dif(np.zeros((5, 5), dtype=np.uint8), 0.5)


def test_isotropic_diffusion_color_shape():
    img = np.full((10, 10, 3), 50, dtype=np.uint8)
    assert fu.isotropic_dif(img, 1).shape == (10, 10, 3)


def test_bilateral_filter_preserves_a_step():
    img = np.zeros((20, 20), dtype=np.uint8)
    img[:, 10:] = 100
    out = fu.bilateral_filter(img, 30, 2, 5, normalize_result=False)
    assert out[10, 8] <= 2 and out[10, 9] <= 2
    assert out[10, 10] >= 98 and out[10, 11] >= 98


# Hough

def test_hough_draws_the_line_across_a_wide_image():
    img = np.zeros((40, 80), dtype=np.uint8)
    img[19:21, :] = 255
    result = bu.hough_linear(img, 3, 10, 50)
    red = marked(result)
    assert red.any(axis=1).any()
    assert max(int(np.count_nonzero(red[i])) for i in range(40)) >= 78


def test_hough_without_edges_returns_the_image():
    img = np.zeros((20, 30), dtype=np.uint8)
    result = bu.hough_linear(img, 3, 10, 50)
    assert result.shape == (20, 30, 3)
    assert not marked(result).any()


# Color input

def color_image():
    img = np.zeros((24, 24, 3), dtype=np.uint8)
    img[6:18, 6:18] = [200, 100, 50]
    return img


def test_detectors_accept_color_images():
    img = color_image()
    assert bu.canny(img, 10, 50).shape == (24, 24)
    assert bu.susan_filter_together(img, 27).shape == (24, 24, 3)
    assert bu.harris(img, 50).shape == (24, 24, 3)
    assert bu.hough_linear(img, 3, 10, 50).shape == (24, 24, 3)


def test_to_gray_and_to_rgb():
    img = color_image()
    gray = iu.to_gray(img)
    assert gray.shape == (24, 24) and gray[10, 10] == round(0.299 * 200 + 0.587 * 100 + 0.114 * 50)
    assert iu.to_rgb(gray).shape == (24, 24, 3)
    assert iu.to_gray(gray) is gray


# SUSAN and active contours

def test_susan_marks_corners_of_a_square():
    _, corners = bu.susan_filter_apart(white_square(), 27)
    red = marked(corners)
    assert red[8:13, 8:13].any()
    assert not red[18:22, 18:22].any()


def test_active_contours_find_the_square():
    img = white_square()
    out = bu.active_contours(img, 15, 15, 24, 24, 255.0, 50, 100)
    lin = marked(out)
    assert lin[10, 20] and lin[20, 10] and lin[29, 20] and lin[20, 29]


# Thresholds

def test_global_threshold_outside_the_image_range():
    img = np.full((5, 5), 7, dtype=np.uint8)
    assert isinstance(tu.global_threshold(img, 100), int)


def test_global_threshold_splits_two_levels():
    img = np.zeros((10, 10), dtype=np.uint8)
    img[:, 5:] = 200
    assert 0 < tu.global_threshold(img, 50) < 200


# SIFT

def textured(seed=0, size=120):
    rng = np.random.default_rng(seed)
    small = (rng.random((size // 8, size // 8)) * 255).astype(np.uint8)
    return np.kron(small, np.ones((8, 8), dtype=np.uint8))


def test_sift_matches_an_image_with_itself():
    img = textured()
    out, ratio, kp, desc = su.sift(img, img, 100)
    assert ratio == 1.0
    assert len(kp) > 0
    assert out.ndim == 3 and out.shape[2] == 3


def test_sift_on_images_without_keypoints():
    blank = np.full((50, 50), 128, dtype=np.uint8)
    _, ratio, _, _ = su.sift(blank, blank, 100)
    assert ratio == 0
    _, ratio, _, _ = su.sift_detector(textured(), blank, 100, 5)
    assert ratio == 0


def test_sift_detector_and_key_points_accept_color():
    img = np.repeat(textured()[:, :, np.newaxis], 3, axis=2)
    out, ratio, _, _ = su.sift_detector(img, img, 100, 5)
    assert ratio == 1.0 and out.shape[2] == 3
    assert su.key_points(img).shape == img.shape


# Basic operations

def test_negative_and_threshold():
    img = np.array([[0, 100], [200, 255]], dtype=np.uint8)
    assert iu.negative(img).tolist() == [[255, 155], [55, 0]]
    assert iu.thresholding(150, img).tolist() == [[0, 0], [255, 255]]

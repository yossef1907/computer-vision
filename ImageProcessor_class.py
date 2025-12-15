import cv2
import numpy as np
from typing import Tuple


class ImageProcessor:
    """
    Class for handling image processing operations.

    All public methods expect a NumPy array (BGR image from OpenCV) and
    return a NumPy array in BGR format as well.
    """

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _validate_image(image: np.ndarray) -> None:
        """Validate that the input is a non-empty NumPy image array."""
        if image is None or not isinstance(image, np.ndarray):
            raise ValueError("Input image must be a non-empty NumPy array.")
        if image.size == 0:
            raise ValueError("Input image is empty.")

    @staticmethod
    def _to_gray(image: np.ndarray) -> np.ndarray:
        """Convert BGR or grayscale image to single-channel grayscale."""
        ImageProcessor._validate_image(image)
        if len(image.shape) > 2:
            return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        return image.copy()

    @staticmethod
    def _to_binary(image: np.ndarray, thresh: int = 127) -> np.ndarray:
        """
        Convert an image to a binary (0/255) image.

        Parameters
        ----------
        image : np.ndarray
            Input BGR or grayscale image.
        thresh : int
            Threshold value used for binarization.
        """
        gray = ImageProcessor._to_gray(image)
        _, binary = cv2.threshold(gray, thresh, 255, cv2.THRESH_BINARY)
        return binary

    @staticmethod
    def _kernel(ksize: int) -> np.ndarray:
        """Create a square structuring element (kernel) of given size."""
        return np.ones((ksize, ksize), np.uint8)

    @staticmethod
    def _to_bgr_like(original: np.ndarray, processed_gray: np.ndarray) -> np.ndarray:
        """
        Convert processed grayscale/binary back to BGR if original was color.
        """
        if len(original.shape) > 2:
            return cv2.cvtColor(processed_gray, cv2.COLOR_GRAY2BGR)
        return processed_gray

    # ------------------------------------------------------------------
    # Noise & smoothing
    # ------------------------------------------------------------------
    @staticmethod
    def add_noise(image: np.ndarray, intensity: float = 0.05) -> np.ndarray:
        """Add random Gaussian-like noise to a BGR image."""
        ImageProcessor._validate_image(image)
        row, col, ch = image.shape
        mean = 0.0
        sigma = intensity * 255.0
        gauss = np.random.normal(mean, sigma, (row, col, ch))
        noisy = image.astype(np.float32) + gauss
        return np.clip(noisy, 0, 255).astype(np.uint8)

    @staticmethod
    def remove_noise(image: np.ndarray) -> np.ndarray:
        """Remove noise using Non-Local Means Denoising for colored images."""
        ImageProcessor._validate_image(image)
        return cv2.fastNlMeansDenoisingColored(image, None, 10, 10, 7, 21)

    @staticmethod
    def mean_filter(image: np.ndarray, ksize: int = 5) -> np.ndarray:
        """Apply mean (average) filter."""
        ImageProcessor._validate_image(image)
        return cv2.blur(image, (ksize, ksize))

    @staticmethod
    def median_filter(image: np.ndarray, ksize: int = 5) -> np.ndarray:
        """Apply median filter."""
        ImageProcessor._validate_image(image)
        return cv2.medianBlur(image, ksize)

    @staticmethod
    def gaussian_filter(image: np.ndarray, ksize: int = 5) -> np.ndarray:
        """Apply Gaussian blur filter."""
        ImageProcessor._validate_image(image)
        return cv2.GaussianBlur(image, (ksize, ksize), 0)

    @staticmethod
    def gaussian_noise(
        image: np.ndarray, mean: float = 0.0, sigma: float = 25.0
    ) -> np.ndarray:
        """Add Gaussian noise with configurable mean and sigma to a BGR image."""
        ImageProcessor._validate_image(image)
        row, col, ch = image.shape
        gauss = np.random.normal(mean, sigma, (row, col, ch))
        noisy = image.astype(np.float32) + gauss
        return np.clip(noisy, 0, 255).astype(np.uint8)

    # ------------------------------------------------------------------
    # Morphological operations
    # ------------------------------------------------------------------
    @staticmethod
    def erosion(
        image: np.ndarray, ksize: int = 5, iterations: int = 1, thresh: int = 127
    ) -> np.ndarray:
        """Apply erosion operation to a binary version of the image."""
        ImageProcessor._validate_image(image)
        binary = ImageProcessor._to_binary(image, thresh)
        kernel = ImageProcessor._kernel(ksize)
        eroded = cv2.erode(binary, kernel, iterations=iterations)
        return ImageProcessor._to_bgr_like(image, eroded)

    @staticmethod
    def dilation(
        image: np.ndarray, ksize: int = 5, iterations: int = 1, thresh: int = 127
    ) -> np.ndarray:
        """Apply dilation operation to a binary version of the image."""
        ImageProcessor._validate_image(image)
        binary = ImageProcessor._to_binary(image, thresh)
        kernel = ImageProcessor._kernel(ksize)
        dilated = cv2.dilate(binary, kernel, iterations=iterations)
        return ImageProcessor._to_bgr_like(image, dilated)

    @staticmethod
    def opening(
        image: np.ndarray, ksize: int = 5, thresh: int = 127
    ) -> np.ndarray:
        """Apply opening operation (erosion followed by dilation)."""
        ImageProcessor._validate_image(image)
        binary = ImageProcessor._to_binary(image, thresh)
        kernel = ImageProcessor._kernel(ksize)
        opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
        return ImageProcessor._to_bgr_like(image, opened)

    @staticmethod
    def closing(
        image: np.ndarray, ksize: int = 5, thresh: int = 127
    ) -> np.ndarray:
        """Apply closing operation (dilation followed by erosion)."""
        ImageProcessor._validate_image(image)
        binary = ImageProcessor._to_binary(image, thresh)
        kernel = ImageProcessor._kernel(ksize)
        closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        return ImageProcessor._to_bgr_like(image, closed)

    @staticmethod
    def boundary_extraction(
        image: np.ndarray, ksize: int = 5, thresh: int = 127
    ) -> np.ndarray:
        """Extract boundaries from the image (binary - eroded)."""
        ImageProcessor._validate_image(image)
        binary = ImageProcessor._to_binary(image, thresh)
        kernel = ImageProcessor._kernel(ksize)
        eroded = cv2.erode(binary, kernel, iterations=1)
        boundary = binary - eroded
        return ImageProcessor._to_bgr_like(image, boundary)

    @staticmethod
    def region_filling(
        image: np.ndarray, ksize: int = 5, thresh: int = 127
    ) -> np.ndarray:
        """Fill holes inside regions using flood fill."""
        ImageProcessor._validate_image(image)
        binary = ImageProcessor._to_binary(image, thresh)

        # Invert image for flood fill
        inverted = cv2.bitwise_not(binary)

        # Create a mask slightly larger than the image
        h, w = binary.shape[:2]
        mask = np.zeros((h + 2, w + 2), np.uint8)

        # Flood fill from the borders
        floodfill = inverted.copy()
        cv2.floodFill(floodfill, mask, (0, 0), 255)

        # Invert floodfilled image
        floodfill_inv = cv2.bitwise_not(floodfill)

        # Combine the original and floodfilled image
        filled = binary | floodfill_inv
        return ImageProcessor._to_bgr_like(image, filled)
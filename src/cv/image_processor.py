import cv2
import numpy as np
from PIL import Image
import logging
from typing import Tuple, Optional

logger = logging.getLogger(__name__)


class ImagePreprocessor:
    def __init__(self, target_size: Tuple[int, int] = (224, 224)):
        self.target_size = target_size

    def load_image(self, image_path: str) -> Optional[np.ndarray]:
        try:
            image = cv2.imread(image_path)
            if image is None:
                image = np.array(Image.open(image_path))
                image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
            return image
        except Exception as e:
            logger.error(f"Failed to load image: {e}")
            return None

    def resize(self, image: np.ndarray, size: Optional[Tuple[int, int]] = None) -> np.ndarray:
        if size is None:
            size = self.target_size
        return cv2.resize(image, size, interpolation=cv2.INTER_AREA)

    def denoise(self, image: np.ndarray) -> np.ndarray:
        return cv2.fastNlMeansDenoisingColored(image, None, 10, 10, 7, 21)

    def enhance_contrast(self, image: np.ndarray) -> np.ndarray:
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l = clahe.apply(l)
        lab = cv2.merge([l, a, b])
        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    def sharpen(self, image: np.ndarray) -> np.ndarray:
        kernel = np.array([[-1, -1, -1],
                          [-1, 9, -1],
                          [-1, -1, -1]])
        return cv2.filter2D(image, -1, kernel)

    def adjust_brightness(self, image: np.ndarray, factor: float = 1.2) -> np.ndarray:
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        hsv = hsv.astype(np.float32)
        hsv[:, :, 2] = hsv[:, :, 2] * factor
        hsv[:, :, 2] = np.clip(hsv[:, :, 2], 0, 255)
        hsv = hsv.astype(np.uint8)
        return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

    def preprocess(self, image: np.ndarray, enhance: bool = True) -> np.ndarray:
        processed = self.resize(image)
        processed = self.denoise(processed)
        if enhance:
            processed = self.enhance_contrast(processed)
        return processed


class ProductDetector:
    def __init__(self):
        self.confidence_threshold = 0.5

    def detect_label_region(self, image: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
        try:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            edges = cv2.Canny(gray, 50, 150)
            contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            if contours:
                largest_contour = max(contours, key=cv2.contourArea)
                x, y, w, h = cv2.boundingRect(largest_contour)
                if w > 50 and h > 50:
                    return (x, y, x + w, y + h)
            return None
        except Exception as e:
            logger.error(f"Label detection failed: {e}")
            return None

    def crop_region(self, image: np.ndarray, bbox: Tuple[int, int, int, int]) -> np.ndarray:
        x1, y1, x2, y2 = bbox
        return image[y1:y2, x1:x2]


def preprocess_image_pipeline(image_path: str) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    preprocessor = ImagePreprocessor()
    detector = ProductDetector()

    original = preprocessor.load_image(image_path)
    if original is None:
        return None, None

    processed = preprocessor.preprocess(original)
    region = detector.detect_label_region(processed)

    if region:
        cropped = detector.crop_region(processed, region)
        return processed, cropped

    return processed, processed

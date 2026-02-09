"""InspireFace service wrapper for face detection and feature extraction."""

from typing import List, Optional, Tuple
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import inspireface as isf

from src.config import EMBEDDING_DIM, MAX_FACES_PER_IMAGE


@dataclass
class FaceDetectionResult:
    """Container for face detection results."""
    
    embedding: np.ndarray  # Face embedding vector
    bbox: Tuple[int, int, int, int]  # Bounding box (x1, y1, x2, y2)
    image_path: str  # Source image path
    face_index: int  # Face index in the image (for multiple faces)


class FaceRecognitionService:
    """Handles face detection and feature extraction using InspireFace."""
    
    def __init__(self, model_path: Optional[str] = None):
        """Initialize InspireFace session.
        
        Args:
            model_path: Path to InspireFace model pack (uses default if None)
        """
        # Enable face recognition in session options
        opt = isf.HF_ENABLE_FACE_RECOGNITION
        self.session = isf.InspireFaceSession(
            opt,
            isf.HF_DETECT_MODE_ALWAYS_DETECT,
            max_detect_num=MAX_FACES_PER_IMAGE
        )
        
    def detect_and_extract(self, image_path: str) -> List[FaceDetectionResult]:
        """Detect faces and extract embeddings from an image.
        
        Args:
            image_path: Path to image file
            
        Returns:
            List of FaceDetectionResult objects, one per detected face
            
        Raises:
            FileNotFoundError: If image file does not exist
            ValueError: If image cannot be loaded
        """
        # Validate image path
        if not Path(image_path).exists():
            raise FileNotFoundError(f"Image not found: {image_path}")
        
        # Load image
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Failed to load image: {image_path}")
        
        # Detect faces
        faces = self.session.face_detection(image)
        
        if not faces:
            return []
        
        results = []
        for idx, face in enumerate(faces):
            # Extract face embedding
            embedding = self.session.face_feature_extract(image, face)
            
            # Get bounding box coordinates from location (x1, y1, x2, y2)
            bbox = face.location
            
            results.append(FaceDetectionResult(
                embedding=np.array(embedding, dtype=np.float32),
                bbox=bbox,
                image_path=image_path,
                face_index=idx
            ))
        
        return results
    
    def extract_single_face(self, image_path: str) -> Optional[np.ndarray]:
        """Extract embedding from a single-face image (for query photos).
        
        Args:
            image_path: Path to image file
            
        Returns:
            Face embedding as numpy array, or None if no face detected
            
        Raises:
            FileNotFoundError: If image file does not exist
            ValueError: If multiple faces detected or image cannot be loaded
        """
        results = self.detect_and_extract(image_path)
        
        if not results:
            return None
        
        if len(results) > 1:
            raise ValueError(
                f"Multiple faces detected in query image: {image_path}. "
                f"Expected single face."
            )
        
        return results[0].embedding
    
    @staticmethod
    def validate_embedding(embedding: np.ndarray) -> bool:
        """Validate embedding dimensions and values.
        
        Args:
            embedding: Face embedding array
            
        Returns:
            True if valid, False otherwise
        """
        if embedding is None or embedding.size == 0:
            return False
        
        if embedding.shape[0] != EMBEDDING_DIM:
            return False
        
        # Check for valid float values (no NaN or Inf)
        if not np.isfinite(embedding).all():
            return False
        
        return True

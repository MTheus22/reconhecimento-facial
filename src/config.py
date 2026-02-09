"""Configuration constants for the face recognition system."""

from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).parent.parent
EVENT_PHOTOS_DIR = PROJECT_ROOT / "event_photos"
QUERY_PHOTOS_DIR = PROJECT_ROOT / "query_photos"
MODELS_DIR = PROJECT_ROOT / "models"

# Milvus configuration
MILVUS_DB_PATH = str(PROJECT_ROOT / "face_recognition.db")
COLLECTION_NAME = "face_embeddings"
EMBEDDING_DIM = 512  # InspireFace standard dimension
METRIC_TYPE = "COSINE"  # Cosine similarity for normalized embeddings

# InspireFace configuration
FACE_DETECTION_MODE = "always_detect"
MAX_FACES_PER_IMAGE = 50  # For event photos with multiple people

# Search parameters
DEFAULT_TOP_K = 10
SIMILARITY_THRESHOLD = 0.48  # Recommended by InspireFace for cosine similarity

"""Utility functions for the face recognition system."""

from pathlib import Path
from typing import List


def ensure_directory_exists(directory: Path) -> None:
    """Create directory if it doesn't exist.
    
    Args:
        directory: Path to directory
    """
    directory.mkdir(parents=True, exist_ok=True)


def get_supported_image_extensions() -> List[str]:
    """Get list of supported image file extensions.
    
    Returns:
        List of file extensions (with dot)
    """
    return ['.jpg', '.jpeg', '.png', '.bmp', '.webp']


def is_image_file(file_path: Path) -> bool:
    """Check if file is a supported image format.
    
    Args:
        file_path: Path to file
        
    Returns:
        True if file is a supported image
    """
    return file_path.suffix.lower() in get_supported_image_extensions()

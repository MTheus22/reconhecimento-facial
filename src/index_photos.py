"""Script to index event photos and extract face embeddings."""

import sys
from pathlib import Path
from typing import List

from src.services.face_service import FaceRecognitionService
from src.services.database_service import VectorDatabaseService
from src.config import EVENT_PHOTOS_DIR


def get_image_files(directory: Path) -> List[Path]:
    """Get all image files from directory.
    
    Args:
        directory: Directory containing images
        
    Returns:
        List of image file paths
    """
    supported_formats = {'.jpg', '.jpeg', '.png', '.bmp'}
    return [
        f for f in directory.iterdir()
        if f.is_file() and f.suffix.lower() in supported_formats
    ]


def index_photos(photos_dir: Path, clear_existing: bool = False) -> None:
    """Index all photos in the directory.
    
    Args:
        photos_dir: Directory containing event photos
        clear_existing: If True, clear existing data before indexing
    """
    # Initialize services
    face_service = FaceRecognitionService()
    db_service = VectorDatabaseService()
    
    # Clear existing data if requested
    if clear_existing:
        print("Clearing existing database...")
        db_service.clear_collection()
    
    # Get image files
    image_files = get_image_files(photos_dir)
    
    if not image_files:
        print(f"No images found in {photos_dir}")
        return
    
    print(f"Found {len(image_files)} images to process")
    
    # Process each image
    total_faces = 0
    processed_images = 0
    
    for idx, image_path in enumerate(image_files, 1):
        try:
            print(f"[{idx}/{len(image_files)}] Processing: {image_path.name}")
            
            # Detect faces and extract embeddings
            faces = face_service.detect_and_extract(str(image_path))
            
            if not faces:
                print(f"  ⚠ No faces detected")
                continue
            
            print(f"  ✓ Detected {len(faces)} face(s)")
            
            # Insert faces into database
            for face in faces:
                if not face_service.validate_embedding(face.embedding):
                    print(f"  ⚠ Invalid embedding for face {face.face_index}")
                    continue
                
                db_service.insert_face(
                    embedding=face.embedding,
                    image_path=str(image_path),
                    face_index=face.face_index,
                    bbox=list(face.bbox)
                )
            
            total_faces += len(faces)
            processed_images += 1
            
        except Exception as e:
            print(f"  ✗ Error processing {image_path.name}: {e}")
            continue
    
    # Print summary
    print("\n" + "="*50)
    print("Indexing Complete")
    print("="*50)
    print(f"Images processed: {processed_images}/{len(image_files)}")
    print(f"Total faces indexed: {total_faces}")
    
    # Show database stats
    stats = db_service.get_collection_stats()
    print(f"Database total faces: {stats['total_faces']}")


def main():
    """Main entry point for indexing script."""
    # Check if event photos directory exists
    if not EVENT_PHOTOS_DIR.exists():
        print(f"Event photos directory not found: {EVENT_PHOTOS_DIR}")
        print("Creating directory...")
        EVENT_PHOTOS_DIR.mkdir(parents=True, exist_ok=True)
        print(f"Please add event photos to: {EVENT_PHOTOS_DIR}")
        return
    
    # Parse command line arguments
    clear_existing = "--clear" in sys.argv
    
    if clear_existing:
        print("⚠ Warning: Existing database will be cleared")
    
    # Run indexing
    index_photos(EVENT_PHOTOS_DIR, clear_existing=clear_existing)


if __name__ == "__main__":
    main()

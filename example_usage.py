"""Example usage of the face recognition system programmatically."""

from pathlib import Path
from src.services.face_service import FaceRecognitionService
from src.services.database_service import VectorDatabaseService


def example_index_single_image():
    """Example: Index a single image with faces."""
    face_service = FaceRecognitionService()
    db_service = VectorDatabaseService()
    
    # Detect and extract faces
    image_path = "event_photos/example.jpg"
    faces = face_service.detect_and_extract(image_path)
    
    print(f"Detected {len(faces)} faces in {image_path}")
    
    # Insert each face into database
    for face in faces:
        db_id = db_service.insert_face(
            embedding=face.embedding,
            image_path=face.image_path,
            face_index=face.face_index,
            bbox=list(face.bbox)
        )
        print(f"  Face {face.face_index} indexed with ID: {db_id}")


def example_search_person():
    """Example: Search for a person."""
    face_service = FaceRecognitionService()
    db_service = VectorDatabaseService()
    
    # Extract query embedding
    query_image = "query_photos/person.jpg"
    query_embedding = face_service.extract_single_face(query_image)
    
    if query_embedding is None:
        print("No face detected in query image")
        return
    
    # Search for similar faces
    results = db_service.search_similar_faces(query_embedding, top_k=5)
    
    print(f"\nFound {len(results)} similar faces:")
    for idx, result in enumerate(results, 1):
        print(f"\n[{idx}] Similarity: {result.similarity:.2%}")
        print(f"    Image: {result.image_path}")
        print(f"    Face: {result.face_index}")
        print(f"    BBox: {result.bbox}")


def example_batch_index():
    """Example: Batch index multiple images."""
    face_service = FaceRecognitionService()
    db_service = VectorDatabaseService()
    
    # Get all images from directory
    event_dir = Path("event_photos")
    image_files = list(event_dir.glob("*.jpg"))
    
    # Collect all faces from all images
    all_faces = []
    for image_path in image_files:
        faces = face_service.detect_and_extract(str(image_path))
        for face in faces:
            all_faces.append({
                "embedding": face.embedding,
                "image_path": face.image_path,
                "face_index": face.face_index,
                "bbox": list(face.bbox)
            })
    
    # Batch insert
    ids = db_service.insert_batch(all_faces)
    print(f"Indexed {len(ids)} faces from {len(image_files)} images")


def example_get_stats():
    """Example: Get database statistics."""
    db_service = VectorDatabaseService()
    stats = db_service.get_collection_stats()
    
    print("Database Statistics:")
    print(f"  Total faces: {stats['total_faces']}")
    print(f"  Collection: {stats['collection_name']}")


if __name__ == "__main__":
    # Uncomment the example you want to run
    
    # example_index_single_image()
    # example_search_person()
    # example_batch_index()
    # example_get_stats()
    
    print("Edit this file to uncomment and run examples")

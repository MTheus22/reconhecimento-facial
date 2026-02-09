"""Script to search for a person in indexed event photos."""

import sys
from pathlib import Path
from typing import Optional

from src.services.face_service import FaceRecognitionService
from src.services.database_service import VectorDatabaseService, SearchResult
from src.config import QUERY_PHOTOS_DIR, SIMILARITY_THRESHOLD, DEFAULT_TOP_K


def format_similarity_score(score: float) -> str:
    """Format similarity score as percentage.
    
    Args:
        score: Cosine similarity score (0-1)
        
    Returns:
        Formatted percentage string
    """
    return f"{score * 100:.2f}%"


def print_search_results(results: list[SearchResult], threshold: float) -> None:
    """Print search results in a formatted table.
    
    Args:
        results: List of search results
        threshold: Similarity threshold for filtering
    """
    if not results:
        print("\n✗ No similar faces found in database")
        return
    
    # Filter by threshold
    filtered_results = [r for r in results if r.similarity >= threshold]
    
    if not filtered_results:
        print(f"\n✗ No faces found with similarity >= {format_similarity_score(threshold)}")
        print(f"  Showing top result anyway:")
        filtered_results = [results[0]]
    
    print(f"\n{'='*80}")
    print(f"Found {len(filtered_results)} matching face(s)")
    print(f"{'='*80}")
    
    for idx, result in enumerate(filtered_results, 1):
        print(f"\n[{idx}] Similarity: {format_similarity_score(result.similarity)}")
        print(f"    Image: {result.image_path}")
        print(f"    Face Index: {result.face_index}")
        print(f"    Bounding Box: {result.bbox}")
        print(f"    Database ID: {result.id}")


def search_person(
    query_image_path: Path,
    top_k: int = DEFAULT_TOP_K,
    threshold: float = SIMILARITY_THRESHOLD
) -> None:
    """Search for a person in the database.
    
    Args:
        query_image_path: Path to query image (single face)
        top_k: Number of top results to retrieve
        threshold: Minimum similarity threshold for matches
    """
    # Initialize services
    face_service = FaceRecognitionService()
    db_service = VectorDatabaseService()
    
    # Check database has data
    stats = db_service.get_collection_stats()
    if stats['total_faces'] == 0:
        print("✗ Database is empty. Please run indexing first.")
        print("  Usage: python -m src.index_photos")
        return
    
    print(f"Database contains {stats['total_faces']} indexed faces")
    print(f"Query image: {query_image_path.name}")
    
    try:
        # Extract embedding from query image
        print("Detecting face in query image...")
        query_embedding = face_service.extract_single_face(str(query_image_path))
        
        if query_embedding is None:
            print("✗ No face detected in query image")
            return
        
        if not face_service.validate_embedding(query_embedding):
            print("✗ Invalid embedding extracted from query image")
            return
        
        print("✓ Face detected and embedding extracted")
        
        # Search for similar faces
        print(f"Searching for top {top_k} similar faces...")
        results = db_service.search_similar_faces(query_embedding, top_k=top_k)
        
        # Display results
        print_search_results(results, threshold)
        
    except ValueError as e:
        print(f"✗ Error: {e}")
    except Exception as e:
        print(f"✗ Unexpected error: {e}")


def main():
    """Main entry point for search script."""
    # Parse command line arguments
    if len(sys.argv) < 2:
        print("Usage: python -m src.search_person <image_path> [--top-k N] [--threshold T]")
        print("\nArguments:")
        print("  image_path    Path to query image (single face)")
        print("  --top-k N     Number of top results (default: 10)")
        print("  --threshold T Minimum similarity threshold (default: 0.48)")
        return
    
    # Get query image path
    query_path = Path(sys.argv[1])
    
    if not query_path.exists():
        print(f"✗ Image not found: {query_path}")
        return
    
    # Parse optional arguments
    top_k = DEFAULT_TOP_K
    threshold = SIMILARITY_THRESHOLD
    
    for i, arg in enumerate(sys.argv):
        if arg == "--top-k" and i + 1 < len(sys.argv):
            try:
                top_k = int(sys.argv[i + 1])
            except ValueError:
                print(f"⚠ Invalid --top-k value: {sys.argv[i + 1]}, using default")
        
        if arg == "--threshold" and i + 1 < len(sys.argv):
            try:
                threshold = float(sys.argv[i + 1])
            except ValueError:
                print(f"⚠ Invalid --threshold value: {sys.argv[i + 1]}, using default")
    
    # Run search
    search_person(query_path, top_k=top_k, threshold=threshold)


if __name__ == "__main__":
    main()

"""Main CLI entry point for face recognition system."""

import sys
from pathlib import Path

from src.config import EVENT_PHOTOS_DIR, QUERY_PHOTOS_DIR


def print_usage():
    """Print usage information."""
    print("Face Recognition System - Event Photo Search")
    print("=" * 50)
    print("\nCommands:")
    print("  index    Index event photos and extract face embeddings")
    print("  search   Search for a person in indexed photos")
    print("  stats    Show database statistics")
    print("  help     Show this help message")
    print("\nUsage:")
    print("  python main.py index [--clear]")
    print("  python main.py search <image_path> [--top-k N] [--threshold T]")
    print("  python main.py stats")
    print("\nExamples:")
    print("  python main.py index")
    print("  python main.py index --clear")
    print("  python main.py search query_photos/person.jpg")
    print("  python main.py search query_photos/person.jpg --top-k 5 --threshold 0.6")


def cmd_index():
    """Run indexing command."""
    from src.index_photos import main as index_main
    index_main()


def cmd_search():
    """Run search command."""
    from src.search_person import search_person
    from src.config import DEFAULT_TOP_K, SIMILARITY_THRESHOLD
    
    if len(sys.argv) < 3:
        print("Usage: python main.py search <image_path> [--top-k N] [--threshold T]")
        print("\nArguments:")
        print("  image_path    Path to query image (single face)")
        print("  --top-k N     Number of top results (default: 10)")
        print("  --threshold T Minimum similarity threshold (default: 0.48)")
        return
    
    # Get query image path (sys.argv[2] because sys.argv[1] is "search")
    query_path = Path(sys.argv[2])
    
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


def cmd_stats():
    """Show database statistics."""
    from src.services.database_service import VectorDatabaseService
    
    db_service = VectorDatabaseService()
    stats = db_service.get_collection_stats()
    
    print("\nDatabase Statistics")
    print("=" * 50)
    print(f"Collection: {stats['collection_name']}")
    print(f"Total indexed faces: {stats['total_faces']}")
    print(f"Database path: {db_service.client.uri}")
    print("\nDirectories:")
    print(f"Event photos: {EVENT_PHOTOS_DIR}")
    print(f"Query photos: {QUERY_PHOTOS_DIR}")


def main():
    """Main CLI entry point."""
    if len(sys.argv) < 2:
        print_usage()
        return
    
    command = sys.argv[1].lower()
    
    if command == "index":
        cmd_index()
    elif command == "search":
        cmd_search()
    elif command == "stats":
        cmd_stats()
    elif command == "help":
        print_usage()
    else:
        print(f"Unknown command: {command}")
        print("Use 'python main.py help' for usage information")


if __name__ == "__main__":
    main()

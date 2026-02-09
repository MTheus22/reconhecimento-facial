"""Milvus vector database service for face embeddings."""

from typing import List, Dict, Any, Optional
from dataclasses import dataclass

import numpy as np
from pymilvus import MilvusClient, DataType

from src.config import (
    MILVUS_DB_PATH,
    COLLECTION_NAME,
    EMBEDDING_DIM,
    METRIC_TYPE,
    DEFAULT_TOP_K
)


@dataclass
class SearchResult:
    """Container for similarity search results."""
    
    id: int  # Milvus entity ID
    image_path: str  # Path to source image
    face_index: int  # Face index in the image
    bbox: List[int]  # Bounding box [x1, y1, x2, y2]
    similarity: float  # Cosine similarity score (0-1)


class VectorDatabaseService:
    """Manages face embeddings in Milvus Lite vector database."""
    
    def __init__(self, db_path: str = MILVUS_DB_PATH):
        """Initialize Milvus Lite client and collection.
        
        Args:
            db_path: Path to local Milvus database file
        """
        self.client = MilvusClient(db_path)
        self.collection_name = COLLECTION_NAME
        self._ensure_collection_exists()
    
    def _ensure_collection_exists(self) -> None:
        """Create collection if it doesn't exist."""
        # Check if collection exists
        collections = self.client.list_collections()
        
        if self.collection_name not in collections:
            # Create collection with schema
            self.client.create_collection(
                collection_name=self.collection_name,
                dimension=EMBEDDING_DIM,
                metric_type=METRIC_TYPE,
                auto_id=True,  # Auto-generate IDs
                consistency_level="Strong"
            )
    
    def insert_face(
        self,
        embedding: np.ndarray,
        image_path: str,
        face_index: int,
        bbox: List[int]
    ) -> int:
        """Insert a face embedding into the database.
        
        Args:
            embedding: Face embedding vector
            image_path: Path to source image
            face_index: Index of face in the image
            bbox: Bounding box coordinates [x1, y1, x2, y2]
            
        Returns:
            Entity ID assigned by Milvus
            
        Raises:
            ValueError: If embedding dimension is incorrect
        """
        if embedding.shape[0] != EMBEDDING_DIM:
            raise ValueError(
                f"Invalid embedding dimension: {embedding.shape[0]}. "
                f"Expected: {EMBEDDING_DIM}"
            )
        
        # Prepare data for insertion
        data = [{
            "vector": embedding.tolist(),
            "image_path": image_path,
            "face_index": face_index,
            "bbox": bbox
        }]
        
        # Insert into collection
        result = self.client.insert(
            collection_name=self.collection_name,
            data=data
        )
        
        # Return the inserted ID
        return result['ids'][0]
    
    def insert_batch(self, faces: List[Dict[str, Any]]) -> List[int]:
        """Insert multiple face embeddings in batch.
        
        Args:
            faces: List of dicts with keys: embedding, image_path, face_index, bbox
            
        Returns:
            List of entity IDs assigned by Milvus
        """
        if not faces:
            return []
        
        # Prepare batch data
        data = []
        for face in faces:
            data.append({
                "vector": face["embedding"].tolist(),
                "image_path": face["image_path"],
                "face_index": face["face_index"],
                "bbox": face["bbox"]
            })
        
        # Insert batch
        result = self.client.insert(
            collection_name=self.collection_name,
            data=data
        )
        
        return result['ids']
    
    def search_similar_faces(
        self,
        query_embedding: np.ndarray,
        top_k: int = DEFAULT_TOP_K
    ) -> List[SearchResult]:
        """Search for similar faces using vector similarity.
        
        Args:
            query_embedding: Query face embedding
            top_k: Number of top results to return
            
        Returns:
            List of SearchResult objects sorted by similarity (descending)
            
        Raises:
            ValueError: If query embedding dimension is incorrect
        """
        if query_embedding.shape[0] != EMBEDDING_DIM:
            raise ValueError(
                f"Invalid query embedding dimension: {query_embedding.shape[0]}. "
                f"Expected: {EMBEDDING_DIM}"
            )
        
        # Perform similarity search
        results = self.client.search(
            collection_name=self.collection_name,
            data=[query_embedding.tolist()],
            limit=top_k,
            output_fields=["image_path", "face_index", "bbox"]
        )
        
        # Parse results
        search_results = []
        for hits in results:
            for hit in hits:
                search_results.append(SearchResult(
                    id=hit['id'],
                    image_path=hit['entity']['image_path'],
                    face_index=hit['entity']['face_index'],
                    bbox=hit['entity']['bbox'],
                    similarity=hit['distance']  # Cosine similarity score
                ))
        
        return search_results
    
    def get_collection_stats(self) -> Dict[str, Any]:
        """Get statistics about the collection.
        
        Returns:
            Dict with collection statistics
        """
        stats = self.client.get_collection_stats(self.collection_name)
        return {
            "total_faces": stats.get("row_count", 0),
            "collection_name": self.collection_name
        }
    
    def clear_collection(self) -> None:
        """Delete all data from the collection (for testing/reset)."""
        self.client.drop_collection(self.collection_name)
        self._ensure_collection_exists()
    
    def close(self) -> None:
        """Close the Milvus client connection."""
        # MilvusClient in Lite mode doesn't require explicit close
        # but we keep this for consistency
        pass

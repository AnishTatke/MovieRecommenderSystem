"""Text embedding extraction for movie descriptions."""

import logging
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional, List, Dict, Any
import hydra
from omegaconf import DictConfig
from tqdm import tqdm
import pickle

try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False
    logging.warning("sentence-transformers not available, using fallback method")

logger = logging.getLogger(__name__)


class TextEmbeddingExtractor:
    """Extract text embeddings from movie descriptions."""
    
    def __init__(self, config: DictConfig):
        """Initialize the text embedding extractor.
        
        Args:
            config: Hydra configuration object
        """
        self.config = config
        self.features_dir = Path(config.features.text_embeddings.base)
        self.features_dir.mkdir(parents=True, exist_ok=True)
        
        self.model_name = config.features.text_embeddings.model_name
        self.max_length = config.features.text_embeddings.max_length
        self.batch_size = config.features.text_embeddings.batch_size
        
        self.model: Optional[SentenceTransformer] = None
        self.embeddings: Optional[np.ndarray] = None
        self.movie_ids: Optional[List[int]] = None
    
    def load_model(self) -> None:
        """Load the sentence transformer model."""
        if not SENTENCE_TRANSFORMERS_AVAILABLE:
            logger.error("sentence-transformers not available")
            return
        
        logger.info(f"Loading model: {self.model_name}")
        try:
            self.model = SentenceTransformer(self.model_name)
            logger.info("Model loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            self.model = None
    
    def extract_embeddings(self, movies_df: pd.DataFrame) -> np.ndarray:
        """Extract embeddings from movie descriptions.
        
        Args:
            movies_df: DataFrame containing movie information with description column
            
        Returns:
            Array of embeddings
        """
        if self.model is None:
            logger.error("Model not loaded")
            return np.array([])
        
        # Prepare text data
        texts = self._prepare_texts(movies_df)
        
        if not texts:
            logger.error("No valid texts found")
            return np.array([])
        
        # Extract embeddings
        logger.info(f"Extracting embeddings for {len(texts)} movies...")
        embeddings = []
        
        for i in tqdm(range(0, len(texts), self.batch_size), desc="Extracting embeddings"):
            batch_texts = texts[i:i + self.batch_size]
            batch_embeddings = self.model.encode(
                batch_texts,
                max_length=self.max_length,
                show_progress_bar=False
            )
            embeddings.append(batch_embeddings)
        
        self.embeddings = np.vstack(embeddings)
        self.movie_ids = movies_df['id'].tolist()
        
        logger.info(f"Extracted embeddings shape: {self.embeddings.shape}")
        return self.embeddings
    
    def _prepare_texts(self, movies_df: pd.DataFrame) -> List[str]:
        """Prepare text data for embedding extraction.
        
        Args:
            movies_df: DataFrame containing movie information
            
        Returns:
            List of prepared text strings
        """
        texts = []
        
        for _, row in movies_df.iterrows():
            text_parts = []
            
            # Add title
            if 'title' in row and pd.notna(row['title']):
                text_parts.append(str(row['title']))
            
            # Add genres
            if 'genres' in row and pd.notna(row['genres']):
                text_parts.append(str(row['genres']))
            
            # Add description/overview
            if 'description' in row and pd.notna(row['description']):
                text_parts.append(str(row['description']))
            elif 'overview' in row and pd.notna(row['overview']):
                text_parts.append(str(row['overview']))
            
            # Combine all parts
            if text_parts:
                combined_text = " ".join(text_parts)
                # Clean and truncate
                combined_text = self._clean_text(combined_text)
                if combined_text:
                    texts.append(combined_text)
                else:
                    texts.append("No description available")
            else:
                texts.append("No description available")
        
        return texts
    
    def _clean_text(self, text: str) -> str:
        """Clean and preprocess text.
        
        Args:
            text: Raw text string
            
        Returns:
            Cleaned text string
        """
        if not text or pd.isna(text):
            return ""
        
        # Convert to string and clean
        text = str(text).strip()
        
        # Remove extra whitespace
        text = " ".join(text.split())
        
        # Truncate if too long
        if len(text) > self.max_length:
            text = text[:self.max_length]
        
        return text
    
    def save_embeddings(self, output_path: Optional[Path] = None) -> None:
        """Save extracted embeddings to disk.
        
        Args:
            output_path: Optional custom output path
        """
        if self.embeddings is None:
            logger.error("No embeddings to save")
            return
        
        if output_path is None:
            output_path = self.features_dir / "movie_embeddings.pkl"
        
        # Save embeddings and metadata
        embeddings_data = {
            'embeddings': self.embeddings,
            'movie_ids': self.movie_ids,
            'model_name': self.model_name,
            'max_length': self.max_length,
            'embedding_dim': self.embeddings.shape[1]
        }
        
        with open(output_path, 'wb') as f:
            pickle.dump(embeddings_data, f)
        
        logger.info(f"Saved embeddings to {output_path}")
        
        # Also save as numpy array for easy loading
        np_path = output_path.with_suffix('.npy')
        np.save(np_path, self.embeddings)
        logger.info(f"Saved embeddings as numpy array to {np_path}")
    
    def load_embeddings(self, input_path: Optional[Path] = None) -> bool:
        """Load embeddings from disk.
        
        Args:
            input_path: Optional custom input path
            
        Returns:
            True if loaded successfully, False otherwise
        """
        if input_path is None:
            input_path = self.features_dir / "movie_embeddings.pkl"
        
        if not input_path.exists():
            logger.warning(f"Embeddings file not found: {input_path}")
            return False
        
        try:
            with open(input_path, 'rb') as f:
                embeddings_data = pickle.load(f)
            
            self.embeddings = embeddings_data['embeddings']
            self.movie_ids = embeddings_data['movie_ids']
            self.model_name = embeddings_data.get('model_name', self.model_name)
            self.max_length = embeddings_data.get('max_length', self.max_length)
            
            logger.info(f"Loaded embeddings: {self.embeddings.shape}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to load embeddings: {e}")
            return False
    
    def get_embedding_for_movie(self, movie_id: int) -> Optional[np.ndarray]:
        """Get embedding for a specific movie.
        
        Args:
            movie_id: Movie ID
            
        Returns:
            Movie embedding vector or None if not found
        """
        if self.embeddings is None or self.movie_ids is None:
            return None
        
        try:
            idx = self.movie_ids.index(movie_id)
            return self.embeddings[idx]
        except ValueError:
            logger.warning(f"Movie ID {movie_id} not found in embeddings")
            return None
    
    def compute_similarity_matrix(self) -> np.ndarray:
        """Compute pairwise similarity matrix between all movies.
        
        Returns:
            Similarity matrix
        """
        if self.embeddings is None:
            logger.error("No embeddings available")
            return np.array([])
        
        logger.info("Computing similarity matrix...")
        
        # Normalize embeddings
        normalized_embeddings = self.embeddings / np.linalg.norm(
            self.embeddings, axis=1, keepdims=True
        )
        
        # Compute cosine similarity
        similarity_matrix = np.dot(normalized_embeddings, normalized_embeddings.T)
        
        logger.info(f"Computed similarity matrix: {similarity_matrix.shape}")
        return similarity_matrix
    
    def find_similar_movies(self, movie_id: int, top_k: int = 10) -> List[tuple]:
        """Find most similar movies to a given movie.
        
        Args:
            movie_id: Target movie ID
            top_k: Number of similar movies to return
            
        Returns:
            List of (movie_id, similarity_score) tuples
        """
        if self.embeddings is None or self.movie_ids is None:
            return []
        
        try:
            idx = self.movie_ids.index(movie_id)
        except ValueError:
            logger.warning(f"Movie ID {movie_id} not found")
            return []
        
        # Get similarities for this movie
        similarities = self.embeddings[idx] @ self.embeddings.T
        
        # Get top-k similar movies (excluding self)
        similar_indices = np.argsort(similarities)[::-1][1:top_k+1]
        
        similar_movies = []
        for sim_idx in similar_indices:
            sim_movie_id = self.movie_ids[sim_idx]
            similarity_score = similarities[sim_idx]
            similar_movies.append((sim_movie_id, similarity_score))
        
        return similar_movies


@hydra.main(config_path="../../conf", config_name="config")
def main(config: DictConfig) -> None:
    """Main function to run text embedding extraction."""
    logging.basicConfig(level=logging.INFO)
    
    # Check if sentence-transformers is available
    if not SENTENCE_TRANSFORMERS_AVAILABLE:
        logger.error("sentence-transformers not available. Install with: pip install sentence-transformers")
        return
    
    # Initialize extractor
    extractor = TextEmbeddingExtractor(config)
    
    # Load model
    extractor.load_model()
    
    # Load movies data
    movies_path = Path(config.data.processed_dir) / "movies_processed.csv"
    if not movies_path.exists():
        logger.error(f"Movies file not found: {movies_path}")
        return
    
    movies_df = pd.read_csv(movies_path)
    logger.info(f"Loaded {len(movies_df)} movies")
    
    # Extract embeddings
    embeddings = extractor.extract_embeddings(movies_df)
    
    if embeddings.size > 0:
        # Save embeddings
        extractor.save_embeddings()
        
        # Compute and save similarity matrix
        similarity_matrix = extractor.compute_similarity_matrix()
        similarity_path = extractor.features_dir / "movie_similarities.npy"
        np.save(similarity_path, similarity_matrix)
        logger.info(f"Saved similarity matrix to {similarity_path}")
        
        logger.info("Text embedding extraction completed successfully")
    else:
        logger.error("Failed to extract embeddings")


if __name__ == "__main__":
    main()

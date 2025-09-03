"""TF-IDF feature extraction for movie descriptions."""

import logging
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional, List, Dict, Any
import hydra
from omegaconf import DictConfig
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import pickle
import json

logger = logging.getLogger(__name__)


class TFIDFExtractor:
    """Extract TF-IDF features from movie descriptions."""
    
    def __init__(self, config: DictConfig):
        """Initialize the TF-IDF extractor.
        
        Args:
            config: Hydra configuration object
        """
        self.config = config
        self.features_dir = Path(config.features.tfidf.base)
        self.features_dir.mkdir(parents=True, exist_ok=True)
        
        # TF-IDF parameters
        self.max_features = config.features.tfidf.max_features
        self.ngram_range = tuple(config.features.tfidf.ngram_range)
        self.min_df = config.features.tfidf.min_df
        self.max_df = config.features.tfidf.max_df
        self.stop_words = config.features.tfidf.stop_words
        
        self.vectorizer: Optional[TfidfVectorizer] = None
        self.tfidf_matrix: Optional[np.ndarray] = None
        self.feature_names: Optional[List[str]] = None
        self.movie_ids: Optional[List[int]] = None
    
    def fit_transform(self, movies_df: pd.DataFrame) -> np.ndarray:
        """Fit the TF-IDF vectorizer and transform the data.
        
        Args:
            movies_df: DataFrame containing movie information with description column
            
        Returns:
            TF-IDF matrix
        """
        logger.info("Fitting TF-IDF vectorizer...")
        
        # Prepare text data
        texts = self._prepare_texts(movies_df)
        
        if not texts:
            logger.error("No valid texts found")
            return np.array([])
        
        # Initialize and fit vectorizer
        self.vectorizer = TfidfVectorizer(
            max_features=self.max_features,
            ngram_range=self.ngram_range,
            min_df=self.min_df,
            max_df=self.max_df,
            stop_words=self.stop_words,
            lowercase=True,
            strip_accents='unicode'
        )
        
        # Fit and transform
        self.tfidf_matrix = self.vectorizer.fit_transform(texts)
        self.feature_names = self.vectorizer.get_feature_names_out().tolist()
        self.movie_ids = movies_df['id'].tolist()
        
        logger.info(f"TF-IDF matrix shape: {self.tfidf_matrix.shape}")
        logger.info(f"Number of features: {len(self.feature_names)}")
        
        return self.tfidf_matrix.toarray()
    
    def transform(self, texts: List[str]) -> np.ndarray:
        """Transform new texts using the fitted vectorizer.
        
        Args:
            texts: List of text strings to transform
            
        Returns:
            TF-IDF matrix for new texts
        """
        if self.vectorizer is None:
            logger.error("Vectorizer not fitted")
            return np.array([])
        
        return self.vectorizer.transform(texts).toarray()
    
    def _prepare_texts(self, movies_df: pd.DataFrame) -> List[str]:
        """Prepare text data for TF-IDF extraction.
        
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
                # Clean text
                combined_text = self._clean_text(combined_text)
                if combined_text:
                    texts.append(combined_text)
                else:
                    texts.append("no description")
            else:
                texts.append("no description")
        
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
        
        # Convert to lowercase
        text = text.lower()
        
        return text
    
    def save_features(self, output_path: Optional[Path] = None) -> None:
        """Save TF-IDF features to disk.
        
        Args:
            output_path: Optional custom output path
        """
        if self.tfidf_matrix is None or self.vectorizer is None:
            logger.error("No features to save")
            return
        
        if output_path is None:
            output_path = self.features_dir / "tfidf_features.pkl"
        
        # Save features and metadata
        features_data = {
            'tfidf_matrix': self.tfidf_matrix,
            'feature_names': self.feature_names,
            'movie_ids': self.movie_ids,
            'vectorizer': self.vectorizer,
            'max_features': self.max_features,
            'ngram_range': self.ngram_range,
            'min_df': self.min_df,
            'max_df': self.max_df
        }
        
        with open(output_path, 'wb') as f:
            pickle.dump(features_data, f)
        
        logger.info(f"Saved TF-IDF features to {output_path}")
        
        # Also save as sparse matrix for easy loading
        sparse_path = output_path.with_suffix('.npz')
        np.savez_compressed(
            sparse_path,
            data=self.tfidf_matrix.data,
            indices=self.tfidf_matrix.indices,
            indptr=self.tfidf_matrix.indptr,
            shape=self.tfidf_matrix.shape
        )
        logger.info(f"Saved sparse matrix to {sparse_path}")
        
        # Save feature names as JSON for human readability
        features_json_path = output_path.with_suffix('.json')
        features_info = {
            'n_movies': len(self.movie_ids),
            'n_features': len(self.feature_names),
            'max_features': self.max_features,
            'ngram_range': self.ngram_range,
            'min_df': self.min_df,
            'max_df': self.max_df,
            'feature_names': self.feature_names[:100]  # First 100 features
        }
        
        with open(features_json_path, 'w') as f:
            json.dump(features_info, f, indent=2)
        
        logger.info(f"Saved features info to {features_json_path}")
    
    def load_features(self, input_path: Optional[Path] = None) -> bool:
        """Load TF-IDF features from disk.
        
        Args:
            input_path: Optional custom input path
            
        Returns:
            True if loaded successfully, False otherwise
        """
        if input_path is None:
            input_path = self.features_dir / "tfidf_features.pkl"
        
        if not input_path.exists():
            logger.warning(f"Features file not found: {input_path}")
            return False
        
        try:
            with open(input_path, 'rb') as f:
                features_data = pickle.load(f)
            
            self.tfidf_matrix = features_data['tfidf_matrix']
            self.feature_names = features_data['feature_names']
            self.movie_ids = features_data['movie_ids']
            self.vectorizer = features_data['vectorizer']
            
            logger.info(f"Loaded TF-IDF features: {self.tfidf_matrix.shape}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to load features: {e}")
            return False
    
    def get_feature_vector_for_movie(self, movie_id: int) -> Optional[np.ndarray]:
        """Get TF-IDF feature vector for a specific movie.
        
        Args:
            movie_id: Movie ID
            
        Returns:
            Feature vector or None if not found
        """
        if self.tfidf_matrix is None or self.movie_ids is None:
            return None
        
        try:
            idx = self.movie_ids.index(movie_id)
            return self.tfidf_matrix[idx].toarray().flatten()
        except ValueError:
            logger.warning(f"Movie ID {movie_id} not found in features")
            return None
    
    def compute_similarity_matrix(self) -> np.ndarray:
        """Compute pairwise similarity matrix between all movies.
        
        Returns:
            Similarity matrix
        """
        if self.tfidf_matrix is None:
            logger.error("No features available")
            return np.array([])
        
        logger.info("Computing TF-IDF similarity matrix...")
        
        # Compute cosine similarity
        similarity_matrix = cosine_similarity(self.tfidf_matrix)
        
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
        if self.tfidf_matrix is None or self.movie_ids is None:
            return []
        
        try:
            idx = self.movie_ids.index(movie_id)
        except ValueError:
            logger.warning(f"Movie ID {movie_id} not found")
            return []
        
        # Get similarities for this movie
        similarities = cosine_similarity(
            self.tfidf_matrix[idx:idx+1], 
            self.tfidf_matrix
        ).flatten()
        
        # Get top-k similar movies (excluding self)
        similar_indices = np.argsort(similarities)[::-1][1:top_k+1]
        
        similar_movies = []
        for sim_idx in similar_indices:
            sim_movie_id = self.movie_ids[sim_idx]
            similarity_score = similarities[sim_idx]
            similar_movies.append((sim_movie_id, similarity_score))
        
        return similar_movies
    
    def get_top_features_for_movie(self, movie_id: int, top_k: int = 10) -> List[tuple]:
        """Get top TF-IDF features for a specific movie.
        
        Args:
            movie_id: Movie ID
            top_k: Number of top features to return
            
        Returns:
            List of (feature_name, tfidf_score) tuples
        """
        if self.tfidf_matrix is None or self.feature_names is None:
            return []
        
        try:
            idx = self.movie_ids.index(movie_id)
        except ValueError:
            logger.warning(f"Movie ID {movie_id} not found")
            return []
        
        # Get feature vector for this movie
        feature_vector = self.tfidf_matrix[idx].toarray().flatten()
        
        # Get top-k features
        top_indices = np.argsort(feature_vector)[::-1][:top_k]
        
        top_features = []
        for feat_idx in top_indices:
            feature_name = self.feature_names[feat_idx]
            tfidf_score = feature_vector[feat_idx]
            top_features.append((feature_name, tfidf_score))
        
        return top_features
    
    def get_feature_importance(self, top_k: int = 20) -> List[tuple]:
        """Get overall most important features across all movies.
        
        Args:
            top_k: Number of top features to return
            
        Returns:
            List of (feature_name, importance_score) tuples
        """
        if self.tfidf_matrix is None or self.feature_names is None:
            return []
        
        # Compute feature importance as mean TF-IDF score across all movies
        feature_importance = np.mean(self.tfidf_matrix.toarray(), axis=0)
        
        # Get top-k features
        top_indices = np.argsort(feature_importance)[::-1][:top_k]
        
        top_features = []
        for feat_idx in top_indices:
            feature_name = self.feature_names[feat_idx]
            importance_score = feature_importance[feat_idx]
            top_features.append((feature_name, importance_score))
        
        return top_features


@hydra.main(config_path="../../conf", config_name="config")
def main(config: DictConfig) -> None:
    """Main function to run TF-IDF feature extraction."""
    logging.basicConfig(level=logging.INFO)
    
    # Initialize extractor
    extractor = TFIDFExtractor(config)
    
    # Load movies data
    movies_path = Path(config.data.processed_dir) / "movies_processed.csv"
    if not movies_path.exists():
        logger.error(f"Movies file not found: {movies_path}")
        return
    
    movies_df = pd.read_csv(movies_path)
    logger.info(f"Loaded {len(movies_df)} movies")
    
    # Extract TF-IDF features
    tfidf_matrix = extractor.fit_transform(movies_df)
    
    if tfidf_matrix.size > 0:
        # Save features
        extractor.save_features()
        
        # Compute and save similarity matrix
        similarity_matrix = extractor.compute_similarity_matrix()
        similarity_path = extractor.features_dir / "tfidf_similarities.npy"
        np.save(similarity_path, similarity_matrix)
        logger.info(f"Saved similarity matrix to {similarity_path}")
        
        # Print feature importance
        top_features = extractor.get_feature_importance(top_k=20)
        logger.info("Top 20 most important features:")
        for feature_name, importance_score in top_features:
            logger.info(f"  {feature_name}: {importance_score:.4f}")
        
        logger.info("TF-IDF feature extraction completed successfully")
    else:
        logger.error("Failed to extract TF-IDF features")


if __name__ == "__main__":
    main()

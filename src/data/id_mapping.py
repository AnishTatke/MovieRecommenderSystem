"""ID mapping utilities for the movie recommender system."""

import logging
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, Tuple, Optional, Union
import pickle
import json

logger = logging.getLogger(__name__)


class IDMapper:
    """Handle ID mappings between different representations."""
    
    def __init__(self):
        """Initialize the ID mapper."""
        self.user_id_to_idx: Dict[int, int] = {}
        self.idx_to_user_id: Dict[int, int] = {}
        self.movie_id_to_idx: Dict[int, int] = {}
        self.idx_to_movie_id: Dict[int, int] = {}
        
        self.n_users: int = 0
        self.n_movies: int = 0
    
    def fit(self, ratings_df: pd.DataFrame) -> None:
        """Fit the mapper to the ratings dataframe.
        
        Args:
            ratings_df: DataFrame with user_id and movie_id columns
        """
        logger.info("Fitting ID mapper...")
        
        # Get unique user and movie IDs
        unique_users = sorted(ratings_df['user_id'].unique())
        unique_movies = sorted(ratings_df['movie_id'].unique())
        
        # Create mappings
        self.user_id_to_idx = {user_id: idx for idx, user_id in enumerate(unique_users)}
        self.idx_to_user_id = {idx: user_id for user_id, idx in self.user_id_to_idx.items()}
        
        self.movie_id_to_idx = {movie_id: idx for idx, movie_id in enumerate(unique_movies)}
        self.idx_to_movie_id = {idx: movie_id for movie_id, idx in self.movie_id_to_idx.items()}
        
        self.n_users = len(unique_users)
        self.n_movies = len(unique_movies)
        
        logger.info(f"Created mappings for {self.n_users} users and {self.n_movies} movies")
    
    def get_user_idx(self, user_id: int) -> int:
        """Get the internal index for a user ID.
        
        Args:
            user_id: External user ID
            
        Returns:
            Internal user index
            
        Raises:
            KeyError: If user_id is not in the mapping
        """
        return self.user_id_to_idx[user_id]
    
    def get_user_id(self, idx: int) -> int:
        """Get the external user ID for an internal index.
        
        Args:
            idx: Internal user index
            
        Returns:
            External user ID
            
        Raises:
            KeyError: If idx is not in the mapping
        """
        return self.idx_to_user_id[idx]
    
    def get_movie_idx(self, movie_id: int) -> int:
        """Get the internal index for a movie ID.
        
        Args:
            movie_id: External movie ID
            
        Returns:
            Internal movie index
            
        Raises:
            KeyError: If movie_id is not in the mapping
        """
        return self.movie_id_to_idx[movie_id]
    
    def get_movie_id(self, idx: int) -> int:
        """Get the external movie ID for an internal index.
        
        Args:
            idx: Internal movie index
            
        Returns:
            External movie ID
            
        Raises:
            KeyError: If idx is not in the mapping
        """
        return self.idx_to_movie_id[idx]
    
    def transform_ratings(self, ratings_df: pd.DataFrame) -> pd.DataFrame:
        """Transform ratings dataframe to use internal indices.
        
        Args:
            ratings_df: DataFrame with user_id and movie_id columns
            
        Returns:
            DataFrame with internal indices
        """
        transformed = ratings_df.copy()
        transformed['user_idx'] = transformed['user_id'].map(self.user_id_to_idx)
        transformed['movie_idx'] = transformed['movie_id'].map(self.movie_id_to_idx)
        
        # Remove rows with missing mappings
        initial_count = len(transformed)
        transformed = transformed.dropna(subset=['user_idx', 'movie_idx'])
        final_count = len(transformed)
        
        if initial_count != final_count:
            logger.warning(f"Removed {initial_count - final_count} ratings with missing mappings")
        
        return transformed
    
    def inverse_transform_ratings(self, ratings_df: pd.DataFrame) -> pd.DataFrame:
        """Transform ratings dataframe back to external IDs.
        
        Args:
            ratings_df: DataFrame with user_idx and movie_idx columns
            
        Returns:
            DataFrame with external IDs
        """
        transformed = ratings_df.copy()
        transformed['user_id'] = transformed['user_idx'].map(self.idx_to_user_id)
        transformed['movie_id'] = transformed['movie_idx'].map(self.idx_to_movie_id)
        
        return transformed
    
    def create_sparse_matrix(self, ratings_df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Create a sparse matrix representation of ratings.
        
        Args:
            ratings_df: DataFrame with user_idx, movie_idx, and rating columns
            
        Returns:
            Tuple of (data, row_indices, col_indices) for sparse matrix
        """
        data = ratings_df['rating'].values
        row_indices = ratings_df['user_idx'].values
        col_indices = ratings_df['movie_idx'].values
        
        return data, row_indices, col_indices
    
    def save_mappings(self, output_dir: Path) -> None:
        """Save the ID mappings to disk.
        
        Args:
            output_dir: Directory to save mappings
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Save as pickle for Python objects
        mappings = {
            'user_id_to_idx': self.user_id_to_idx,
            'idx_to_user_id': self.idx_to_user_id,
            'movie_id_to_idx': self.movie_id_to_idx,
            'idx_to_movie_id': self.idx_to_movie_id,
            'n_users': self.n_users,
            'n_movies': self.n_movies
        }
        
        pickle_path = output_dir / "id_mappings.pkl"
        with open(pickle_path, 'wb') as f:
            pickle.dump(mappings, f)
        
        # Save as JSON for human readability
        json_path = output_dir / "id_mappings.json"
        json_mappings = {
            'n_users': self.n_users,
            'n_movies': self.n_movies,
            'user_id_to_idx': {str(k): v for k, v in self.user_id_to_idx.items()},
            'movie_id_to_idx': {str(k): v for k, v in self.movie_id_to_idx.items()}
        }
        
        with open(json_path, 'w') as f:
            json.dump(json_mappings, f, indent=2)
        
        logger.info(f"Saved ID mappings to {output_dir}")
    
    def load_mappings(self, input_dir: Path) -> None:
        """Load ID mappings from disk.
        
        Args:
            input_dir: Directory containing mapping files
        """
        input_dir = Path(input_dir)
        pickle_path = input_dir / "id_mappings.pkl"
        
        if pickle_path.exists():
            with open(pickle_path, 'rb') as f:
                mappings = pickle.load(f)
            
            self.user_id_to_idx = mappings['user_id_to_idx']
            self.idx_to_user_id = mappings['idx_to_user_id']
            self.movie_id_to_idx = mappings['movie_id_to_idx']
            self.idx_to_movie_id = mappings['idx_to_movie_id']
            self.n_users = mappings['n_users']
            self.n_movies = mappings['n_movies']
            
            logger.info(f"Loaded ID mappings: {self.n_users} users, {self.n_movies} movies")
        else:
            logger.warning(f"Mapping file not found: {pickle_path}")
    
    def get_mapping_summary(self) -> Dict[str, Union[int, Dict[int, int]]]:
        """Get a summary of the current mappings.
        
        Returns:
            Dictionary containing mapping information
        """
        return {
            'n_users': self.n_users,
            'n_movies': self.n_movies,
            'user_id_to_idx': self.user_id_to_idx,
            'movie_id_to_idx': self.movie_id_to_idx
        }


def create_id_mappings(ratings_df: pd.DataFrame, output_dir: Path) -> IDMapper:
    """Convenience function to create and save ID mappings.
    
    Args:
        ratings_df: DataFrame with user_id and movie_id columns
        output_dir: Directory to save mappings
        
    Returns:
        Fitted IDMapper instance
    """
    mapper = IDMapper()
    mapper.fit(ratings_df)
    mapper.save_mappings(output_dir)
    return mapper

"""Data loading and preprocessing for the movie recommender system."""

import logging
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple, Optional, Dict, Any
from sklearn.model_selection import train_test_split
import hydra
from omegaconf import DictConfig

logger = logging.getLogger(__name__)


class MovieDataLoader:
    """Load and preprocess movie recommendation data."""
    
    def __init__(self, config: DictConfig):
        """Initialize the data loader with configuration.
        
        Args:
            config: Hydra configuration object
        """
        self.config = config
        self.raw_dir = Path(config.data.raw_dir)
        self.processed_dir = Path(config.data.processed_dir)
        self.interim_dir = Path(config.data.interim_dir)
        
        # Create directories if they don't exist
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        self.interim_dir.mkdir(parents=True, exist_ok=True)
        
        # Data storage
        self.movies_df: Optional[pd.DataFrame] = None
        self.ratings_df: Optional[pd.DataFrame] = None
        self.users_df: Optional[pd.DataFrame] = None
        
    def load_raw_data(self) -> None:
        """Load raw data files from the raw directory."""
        logger.info("Loading raw data files...")
        
        # Load movies data
        movies_path = self.raw_dir / self.config.data.movies_file
        if movies_path.exists():
            self.movies_df = pd.read_csv(movies_path)
            logger.info(f"Loaded {len(self.movies_df)} movies")
        else:
            logger.warning(f"Movies file not found: {movies_path}")
            self.movies_df = pd.DataFrame()
        
        # Load ratings data
        ratings_path = self.raw_dir / self.config.data.ratings_file
        if ratings_path.exists():
            self.ratings_df = pd.read_csv(ratings_path)
            logger.info(f"Loaded {len(self.ratings_df)} ratings")
        else:
            logger.warning(f"Ratings file not found: {ratings_path}")
            self.ratings_df = pd.DataFrame()
        
        # Load users data (optional)
        users_path = self.raw_dir / self.config.data.users_file
        if users_path.exists():
            self.users_df = pd.read_csv(users_path)
            logger.info(f"Loaded {len(self.users_df)} users")
        else:
            logger.info("Users file not found, will create basic user info")
            self.users_df = pd.DataFrame()
    
    def preprocess_data(self) -> None:
        """Preprocess the loaded data."""
        logger.info("Preprocessing data...")
        
        if self.ratings_df.empty or self.movies_df.empty:
            logger.error("Cannot preprocess empty data")
            return
        
        # Clean ratings data
        self._clean_ratings()
        
        # Clean movies data
        self._clean_movies()
        
        # Filter by minimum ratings
        self._filter_by_minimum_ratings()
        
        # Create user-item matrix
        self._create_user_item_matrix()
        
        logger.info("Data preprocessing completed")
    
    def _clean_ratings(self) -> None:
        """Clean the ratings dataframe."""
        # Remove duplicates
        initial_count = len(self.ratings_df)
        self.ratings_df = self.ratings_df.drop_duplicates()
        logger.info(f"Removed {initial_count - len(self.ratings_df)} duplicate ratings")
        
        # Ensure proper data types
        self.ratings_df['user_id'] = self.ratings_df['user_id'].astype(int)
        self.ratings_df['movie_id'] = self.ratings_df['movie_id'].astype(int)
        self.ratings_df['rating'] = self.ratings_df['rating'].astype(float)
        
        # Filter valid ratings (assuming 1-5 scale)
        self.ratings_df = self.ratings_df[
            (self.ratings_df['rating'] >= 1.0) & 
            (self.ratings_df['rating'] <= 5.0)
        ]
        logger.info(f"Filtered to {len(self.ratings_df)} valid ratings")
    
    def _clean_movies(self) -> None:
        """Clean the movies dataframe."""
        # Remove duplicates
        initial_count = len(self.movies_df)
        self.movies_df = self.movies_df.drop_duplicates(subset=['id'])
        logger.info(f"Removed {initial_count - len(self.movies_df)} duplicate movies")
        
        # Ensure proper data types
        self.movies_df['id'] = self.movies_df['id'].astype(int)
        
        # Clean genres (if present)
        if 'genres' in self.movies_df.columns:
            self.movies_df['genres'] = self.movies_df['genres'].fillna('Unknown')
    
    def _filter_by_minimum_ratings(self) -> None:
        """Filter users and movies by minimum rating counts."""
        min_user_ratings = self.config.data.min_ratings_per_user
        min_movie_ratings = self.config.data.min_ratings_per_movie
        
        # Filter users
        user_rating_counts = self.ratings_df['user_id'].value_counts()
        valid_users = user_rating_counts[user_rating_counts >= min_user_ratings].index
        self.ratings_df = self.ratings_df[self.ratings_df['user_id'].isin(valid_users)]
        logger.info(f"Filtered to {len(valid_users)} users with >= {min_user_ratings} ratings")
        
        # Filter movies
        movie_rating_counts = self.ratings_df['movie_id'].value_counts()
        valid_movies = movie_rating_counts[movie_rating_counts >= min_movie_ratings].index
        self.ratings_df = self.ratings_df[self.ratings_df['movie_id'].isin(valid_movies)]
        logger.info(f"Filtered to {len(valid_movies)} movies with >= {min_movie_ratings} ratings")
        
        # Update movies dataframe
        self.movies_df = self.movies_df[self.movies_df['id'].isin(valid_movies)]
    
    def _create_user_item_matrix(self) -> None:
        """Create a user-item rating matrix."""
        # Create pivot table
        self.ratings_matrix = self.ratings_df.pivot(
            index='user_id', 
            columns='movie_id', 
            values='rating'
        ).fillna(0)
        
        logger.info(f"Created rating matrix: {self.ratings_matrix.shape}")
    
    def split_data(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Split data into training and testing sets.
        
        Returns:
            Tuple of (train_ratings, test_ratings) dataframes
        """
        logger.info("Splitting data into train/test sets...")
        
        test_size = self.config.data.test_size
        random_state = self.config.data.random_state
        
        train_ratings, test_ratings = train_test_split(
            self.ratings_df,
            test_size=test_size,
            random_state=random_state,
            stratify=self.ratings_df['user_id']
        )
        
        logger.info(f"Split data: {len(train_ratings)} train, {len(test_ratings)} test")
        return train_ratings, test_ratings
    
    def save_processed_data(self) -> None:
        """Save processed data to the processed directory."""
        logger.info("Saving processed data...")
        
        # Save processed ratings
        ratings_path = self.processed_dir / "ratings_processed.csv"
        self.ratings_df.to_csv(ratings_path, index=False)
        logger.info(f"Saved processed ratings to {ratings_path}")
        
        # Save processed movies
        movies_path = self.processed_dir / "movies_processed.csv"
        self.movies_df.to_csv(movies_path, index=False)
        logger.info(f"Saved processed movies to {movies_path}")
        
        # Save rating matrix
        matrix_path = self.processed_dir / "ratings_matrix.npz"
        np.savez_compressed(
            matrix_path,
            data=self.ratings_matrix.values,
            index=self.ratings_matrix.index.values,
            columns=self.ratings_matrix.columns.values
        )
        logger.info(f"Saved rating matrix to {matrix_path}")
    
    def get_data_summary(self) -> Dict[str, Any]:
        """Get a summary of the loaded data.
        
        Returns:
            Dictionary containing data summary statistics
        """
        if self.ratings_df.empty:
            return {"error": "No data loaded"}
        
        summary = {
            "total_users": self.ratings_df['user_id'].nunique(),
            "total_movies": self.ratings_df['movie_id'].nunique(),
            "total_ratings": len(self.ratings_df),
            "rating_range": (self.ratings_df['rating'].min(), self.ratings_df['rating'].max()),
            "avg_rating": self.ratings_df['rating'].mean(),
            "sparsity": 1 - (len(self.ratings_df) / (self.ratings_df['user_id'].nunique() * self.ratings_df['movie_id'].nunique()))
        }
        
        return summary


@hydra.main(config_path="../../conf", config_name="config")
def main(config: DictConfig) -> None:
    """Main function to run the data loader."""
    logging.basicConfig(level=logging.INFO)
    
    # Initialize loader
    loader = MovieDataLoader(config)
    
    # Load and process data
    loader.load_raw_data()
    loader.preprocess_data()
    
    # Split data
    train_ratings, test_ratings = loader.split_data()
    
    # Save processed data
    loader.save_processed_data()
    
    # Print summary
    summary = loader.get_data_summary()
    logger.info("Data Summary:")
    for key, value in summary.items():
        logger.info(f"  {key}: {value}")


if __name__ == "__main__":
    main()

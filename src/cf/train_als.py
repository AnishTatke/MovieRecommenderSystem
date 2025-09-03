"""ALS (Alternating Least Squares) training for collaborative filtering."""

import logging
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional, Tuple, Dict, Any
import hydra
from omegaconf import DictConfig
import mlflow
import pickle
import joblib
from scipy.sparse import csr_matrix

try:
    import implicit
    IMPLICIT_AVAILABLE = True
except ImportError:
    IMPLICIT_AVAILABLE = False
    logging.warning("implicit not available, install with: pip install implicit")

logger = logging.getLogger(__name__)


class ALSTrainer:
    """Train ALS model for collaborative filtering."""
    
    def __init__(self, config: DictConfig):
        """Initialize the ALS trainer.
        
        Args:
            config: Hydra configuration object
        """
        self.config = config
        self.models_dir = Path(config.models.collaborative_filtering.base)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        
        # ALS parameters
        self.factors = config.models.collaborative_filtering.als.factors
        self.regularization = config.models.collaborative_filtering.als.regularization
        self.iterations = config.models.collaborative_filtering.als.iterations
        self.random_state = config.models.collaborative_filtering.als.random_state
        self.use_gpu = config.models.collaborative_filtering.als.use_gpu
        self.num_threads = config.models.collaborative_filtering.als.num_threads
        
        self.model: Optional[implicit.als.AlternatingLeastSquares] = None
        self.user_factors: Optional[np.ndarray] = None
        self.item_factors: Optional[np.ndarray] = None
        
        # MLflow setup
        mlflow.set_tracking_uri(config.mlflow.tracking_uri)
        mlflow.set_experiment(config.mlflow.experiment_name)
    
    def load_data(self) -> Tuple[csr_matrix, pd.DataFrame, pd.DataFrame]:
        """Load training data.
        
        Returns:
            Tuple of (ratings_matrix, movies_df, id_mapper)
        """
        logger.info("Loading training data...")
        
        # Load processed ratings
        ratings_path = Path(self.config.data.processed_dir) / "ratings_processed.csv"
        if not ratings_path.exists():
            raise FileNotFoundError(f"Ratings file not found: {ratings_path}")
        
        ratings_df = pd.read_csv(ratings_path)
        logger.info(f"Loaded {len(ratings_df)} ratings")
        
        # Load movies data
        movies_path = Path(self.config.data.processed_dir) / "movies_processed.csv"
        if not movies_path.exists():
            raise FileNotFoundError(f"Movies file not found: {movies_path}")
        
        movies_df = pd.read_csv(movies_path)
        logger.info(f"Loaded {len(movies_df)} movies")
        
        # Load ID mappings
        from ..data.id_mapping import IDMapper
        id_mapper = IDMapper()
        id_mapper.load_mappings(Path(self.config.data.processed_dir))
        
        # Transform ratings to internal indices
        ratings_transformed = id_mapper.transform_ratings(ratings_df)
        
        # Create sparse matrix
        ratings_matrix = csr_matrix(
            (ratings_transformed['rating'], 
             (ratings_transformed['user_idx'], ratings_transformed['movie_idx'])),
            shape=(id_mapper.n_users, id_mapper.n_movies)
        )
        
        logger.info(f"Created ratings matrix: {ratings_matrix.shape}")
        return ratings_matrix, movies_df, id_mapper
    
    def train(self, ratings_matrix: csr_matrix) -> implicit.als.AlternatingLeastSquares:
        """Train the ALS model.
        
        Args:
            ratings_matrix: Sparse matrix of user-item ratings
            
        Returns:
            Trained ALS model
        """
        if not IMPLICIT_AVAILABLE:
            raise ImportError("implicit library not available")
        
        logger.info("Training ALS model...")
        
        # Initialize model
        self.model = implicit.als.AlternatingLeastSquares(
            factors=self.factors,
            regularization=self.regularization,
            iterations=self.iterations,
            random_state=self.random_state,
            use_gpu=self.use_gpu,
            num_threads=self.num_threads
        )
        
        # Convert to implicit format (confidence matrix)
        # For explicit ratings, we can use the rating values directly
        confidence_matrix = ratings_matrix.astype(np.float32)
        
        # Train model
        with mlflow.start_run():
            # Log parameters
            mlflow.log_params({
                "algorithm": "ALS",
                "factors": self.factors,
                "regularization": self.regularization,
                "iterations": self.iterations,
                "random_state": self.random_state,
                "use_gpu": self.use_gpu,
                "num_threads": self.num_threads
            })
            
            # Log data info
            mlflow.log_params({
                "n_users": ratings_matrix.shape[0],
                "n_items": ratings_matrix.shape[1],
                "n_ratings": ratings_matrix.nnz,
                "sparsity": 1 - (ratings_matrix.nnz / (ratings_matrix.shape[0] * ratings_matrix.shape[1]))
            })
            
            # Train model
            self.model.fit(confidence_matrix)
            
            # Get factors
            self.user_factors = self.model.user_factors
            self.item_factors = self.model.item_factors
            
            # Log model info
            mlflow.log_params({
                "user_factors_shape": self.user_factors.shape,
                "item_factors_shape": self.item_factors.shape
            })
            
            # Log model
            mlflow.sklearn.log_model(self.model, "als_model")
            
            logger.info("ALS model training completed")
        
        return self.model
    
    def save_model(self, output_path: Optional[Path] = None) -> None:
        """Save the trained model to disk.
        
        Args:
            output_path: Optional custom output path
        """
        if self.model is None:
            logger.error("No model to save")
            return
        
        if output_path is None:
            output_path = self.models_dir / "als_model.pkl"
        
        # Save model
        with open(output_path, 'wb') as f:
            pickle.dump(self.model, f)
        
        logger.info(f"Saved ALS model to {output_path}")
        
        # Save factors separately
        factors_path = output_path.with_suffix('.npz')
        np.savez_compressed(
            factors_path,
            user_factors=self.user_factors,
            item_factors=self.item_factors
        )
        logger.info(f"Saved factors to {factors_path}")
        
        # Save as joblib for scikit-learn compatibility
        joblib_path = output_path.with_suffix('.joblib')
        joblib.dump(self.model, joblib_path)
        logger.info(f"Saved model as joblib to {joblib_path}")
    
    def load_model(self, input_path: Optional[Path] = None) -> bool:
        """Load a trained model from disk.
        
        Args:
            input_path: Optional custom input path
            
        Returns:
            True if loaded successfully, False otherwise
        """
        if input_path is None:
            input_path = self.models_dir / "als_model.pkl"
        
        if not input_path.exists():
            logger.warning(f"Model file not found: {input_path}")
            return False
        
        try:
            with open(input_path, 'rb') as f:
                self.model = pickle.load(f)
            
            # Load factors
            factors_path = input_path.with_suffix('.npz')
            if factors_path.exists():
                factors_data = np.load(factors_path)
                self.user_factors = factors_data['user_factors']
                self.item_factors = factors_data['item_factors']
            
            logger.info("ALS model loaded successfully")
            return True
            
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            return False
    
    def get_recommendations(self, user_idx: int, n_recommendations: int = 10) -> Tuple[np.ndarray, np.ndarray]:
        """Get recommendations for a user.
        
        Args:
            user_idx: User index
            n_recommendations: Number of recommendations to return
            
        Returns:
            Tuple of (item_indices, scores)
        """
        if self.model is None:
            logger.error("Model not loaded")
            return np.array([]), np.array([])
        
        try:
            item_indices, scores = self.model.recommend(
                user_idx, 
                self.model.user_items(user_idx),
                N=n_recommendations,
                filter_already_liked_items=True
            )
            return item_indices, scores
        except Exception as e:
            logger.error(f"Failed to get recommendations: {e}")
            return np.array([]), np.array([])
    
    def get_similar_items(self, item_idx: int, n_similar: int = 10) -> Tuple[np.ndarray, np.ndarray]:
        """Get similar items to a given item.
        
        Args:
            item_idx: Item index
            n_similar: Number of similar items to return
            
        Returns:
            Tuple of (item_indices, similarities)
        """
        if self.model is None:
            logger.error("Model not loaded")
            return np.array([]), np.array([])
        
        try:
            similar_items = self.model.similar_items(item_idx, N=n_similar)
            item_indices = np.array([item for item, _ in similar_items])
            similarities = np.array([score for _, score in similar_items])
            return item_indices, similarities
        except Exception as e:
            logger.error(f"Failed to get similar items: {e}")
            return np.array([]), np.array([])
    
    def evaluate_model(self, test_ratings: pd.DataFrame, id_mapper) -> Dict[str, float]:
        """Evaluate the model on test data.
        
        Args:
            test_ratings: Test ratings dataframe
            id_mapper: ID mapper instance
            
        Returns:
            Dictionary of evaluation metrics
        """
        if self.model is None:
            logger.error("Model not loaded")
            return {}
        
        logger.info("Evaluating ALS model...")
        
        # Transform test ratings
        test_transformed = id_mapper.transform_ratings(test_ratings)
        
        # Calculate predictions
        predictions = []
        actuals = []
        
        for _, row in test_transformed.iterrows():
            user_idx = row['user_idx']
            item_idx = row['movie_idx']
            actual_rating = row['rating']
            
            try:
                # Get predicted score
                predicted_score = self.model.predict(user_idx, item_idx)
                predictions.append(predicted_score)
                actuals.append(actual_rating)
            except:
                continue
        
        if not predictions:
            logger.warning("No valid predictions for evaluation")
            return {}
        
        # Calculate metrics
        predictions = np.array(predictions)
        actuals = np.array(actuals)
        
        mse = np.mean((predictions - actuals) ** 2)
        rmse = np.sqrt(mse)
        mae = np.mean(np.abs(predictions - actuals))
        
        # Calculate correlation
        correlation = np.corrcoef(predictions, actuals)[0, 1] if len(predictions) > 1 else 0
        
        metrics = {
            'mse': mse,
            'rmse': rmse,
            'mae': mae,
            'correlation': correlation,
            'n_predictions': len(predictions)
        }
        
        # Log metrics to MLflow
        mlflow.log_metrics(metrics)
        
        logger.info("Evaluation completed:")
        for metric, value in metrics.items():
            logger.info(f"  {metric}: {value:.4f}")
        
        return metrics


@hydra.main(config_path="../../conf", config_name="config")
def main(config: DictConfig) -> None:
    """Main function to run ALS training."""
    logging.basicConfig(level=logging.INFO)
    
    # Check if implicit is available
    if not IMPLICIT_AVAILABLE:
        logger.error("implicit library not available. Install with: pip install implicit")
        return
    
    # Initialize trainer
    trainer = ALSTrainer(config)
    
    try:
        # Load data
        ratings_matrix, movies_df, id_mapper = trainer.load_data()
        
        # Train model
        model = trainer.train(ratings_matrix)
        
        # Save model
        trainer.save_model()
        
        # Evaluate model (if test data available)
        test_ratings_path = Path(config.data.processed_dir) / "test_ratings.csv"
        if test_ratings_path.exists():
            test_ratings = pd.read_csv(test_ratings_path)
            metrics = trainer.evaluate_model(test_ratings, id_mapper)
            logger.info("Model evaluation completed")
        
        logger.info("ALS training completed successfully")
        
    except Exception as e:
        logger.error(f"Training failed: {e}")
        raise


if __name__ == "__main__":
    main()

"""FastAPI application for the movie recommender system."""

import logging
from typing import List, Optional
from fastapi import FastAPI, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
from pydantic import BaseModel
import mlflow
import pandas as pd
from pathlib import Path

from . import schemas

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Movie Recommender System API",
    description="A comprehensive movie recommendation system with collaborative filtering, content-based filtering, and hybrid approaches",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables for models and data
movies_df: Optional[pd.DataFrame] = None
id_mapper = None
als_model = None
text_embeddings = None
tfidf_features = None


@app.on_event("startup")
async def startup_event():
    """Initialize models and data on startup."""
    global movies_df, id_mapper, als_model, text_embeddings, tfidf_features
    
    logger.info("Starting up Movie Recommender System API...")
    
    try:
        # Load movies data
        movies_path = Path("data/processed/movies_processed.csv")
        if movies_path.exists():
            movies_df = pd.read_csv(movies_path)
            logger.info(f"Loaded {len(movies_df)} movies")
        
        # Load ID mappings
        from ..data.id_mapping import IDMapper
        id_mapper = IDMapper()
        id_mapper.load_mappings(Path("data/processed"))
        logger.info("Loaded ID mappings")
        
        # Load ALS model
        als_path = Path("models/collaborative_filtering/als_model.pkl")
        if als_path.exists():
            import pickle
            with open(als_path, 'rb') as f:
                als_model = pickle.load(f)
            logger.info("Loaded ALS model")
        
        # Load text embeddings
        embeddings_path = Path("features/text_embeddings/movie_embeddings.pkl")
        if embeddings_path.exists():
            import pickle
            with open(embeddings_path, 'rb') as f:
                text_embeddings = pickle.load(f)
            logger.info("Loaded text embeddings")
        
        # Load TF-IDF features
        tfidf_path = Path("features/tfidf/tfidf_features.pkl")
        if tfidf_path.exists():
            import pickle
            with open(tfidf_path, 'rb') as f:
                tfidf_features = pickle.load(f)
            logger.info("Loaded TF-IDF features")
        
        logger.info("Startup completed successfully")
        
    except Exception as e:
        logger.error(f"Startup failed: {e}")
        logger.warning("Some models may not be available")


@app.get("/")
async def root():
    """Root endpoint."""
    return {
        "message": "Movie Recommender System API",
        "version": "1.0.0",
        "status": "running"
    }


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    models_loaded = {
        "movies_data": movies_df is not None,
        "id_mapper": id_mapper is not None,
        "als_model": als_model is not None,
        "text_embeddings": text_embeddings is not None,
        "tfidf_features": tfidf_features is not None
    }
    
    return {
        "status": "healthy",
        "models_loaded": models_loaded,
        "total_movies": len(movies_df) if movies_df is not None else 0
    }


@app.get("/movies", response_model=List[schemas.Movie])
async def get_movies(limit: int = 100, offset: int = 0):
    """Get a list of movies."""
    if movies_df is None:
        raise HTTPException(status_code=503, detail="Movies data not loaded")
    
    movies = movies_df.iloc[offset:offset + limit]
    return [schemas.Movie(**movie.to_dict()) for _, movie in movies.iterrows()]


@app.get("/movies/{movie_id}", response_model=schemas.Movie)
async def get_movie(movie_id: int):
    """Get a specific movie by ID."""
    if movies_df is None:
        raise HTTPException(status_code=503, detail="Movies data not loaded")
    
    movie = movies_df[movies_df['id'] == movie_id]
    if movie.empty:
        raise HTTPException(status_code=404, detail="Movie not found")
    
    return schemas.Movie(**movie.iloc[0].to_dict())


@app.post("/recommend", response_model=schemas.RecommendationResponse)
async def get_recommendations(request: schemas.RecommendationRequest):
    """Get movie recommendations for a user."""
    if als_model is None:
        raise HTTPException(status_code=503, detail="ALS model not loaded")
    
    try:
        # Get user index
        user_idx = id_mapper.get_user_idx(request.user_id)
        
        # Get recommendations from ALS model
        item_indices, scores = als_model.recommend(
            user_idx,
            als_model.user_items(user_idx),
            N=request.n_recommendations,
            filter_already_liked_items=True
        )
        
        # Convert indices back to movie IDs
        movie_ids = [id_mapper.get_movie_id(idx) for idx in item_indices]
        
        # Get movie details
        recommended_movies = []
        for movie_id, score in zip(movie_ids, scores):
            movie = movies_df[movies_df['id'] == movie_id]
            if not movie.empty:
                movie_data = movie.iloc[0].to_dict()
                recommended_movies.append(schemas.RecommendedMovie(
                    movie_id=movie_id,
                    title=movie_data.get('title', 'Unknown'),
                    genres=movie_data.get('genres', 'Unknown'),
                    score=float(score)
                ))
        
        return schemas.RecommendationResponse(
            user_id=request.user_id,
            recommendations=recommended_movies
        )
        
    except KeyError as e:
        raise HTTPException(status_code=404, detail=f"User not found: {e}")
    except Exception as e:
        logger.error(f"Error getting recommendations: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


@app.get("/movies/{movie_id}/similar", response_model=List[schemas.SimilarMovie])
async def get_similar_movies(movie_id: int, limit: int = 10):
    """Get similar movies to a given movie."""
    if als_model is None:
        raise HTTPException(status_code=503, detail="ALS model not loaded")
    
    try:
        # Get movie index
        movie_idx = id_mapper.get_movie_idx(movie_id)
        
        # Get similar movies from ALS model
        similar_items = als_model.similar_items(movie_idx, N=limit)
        
        # Convert indices back to movie IDs and get details
        similar_movies = []
        for item_idx, similarity in similar_items:
            similar_movie_id = id_mapper.get_movie_id(item_idx)
            movie = movies_df[movies_df['id'] == similar_movie_id]
            if not movie.empty:
                movie_data = movie.iloc[0].to_dict()
                similar_movies.append(schemas.SimilarMovie(
                    movie_id=similar_movie_id,
                    title=movie_data.get('title', 'Unknown'),
                    genres=movie_data.get('genres', 'Unknown'),
                    similarity=float(similarity)
                ))
        
        return similar_movies
        
    except KeyError as e:
        raise HTTPException(status_code=404, detail=f"Movie not found: {e}")
    except Exception as e:
        logger.error(f"Error getting similar movies: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


@app.get("/stats")
async def get_stats():
    """Get system statistics."""
    if movies_df is None:
        raise HTTPException(status_code=503, detail="Movies data not loaded")
    
    # Basic stats
    total_movies = len(movies_df)
    
    # Genre distribution
    if 'genres' in movies_df.columns:
        genre_counts = movies_df['genres'].value_counts().head(10).to_dict()
    else:
        genre_counts = {}
    
    # Model status
    model_status = {
        "als_model": als_model is not None,
        "text_embeddings": text_embeddings is not None,
        "tfidf_features": tfidf_features is not None
    }
    
    return {
        "total_movies": total_movies,
        "top_genres": genre_counts,
        "model_status": model_status
    }


if __name__ == "__main__":
    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )

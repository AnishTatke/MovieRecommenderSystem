"""Pydantic schemas for the movie recommender system API."""

from pydantic import BaseModel, Field
from typing import List, Optional
from datetime import datetime


class Movie(BaseModel):
    """Movie schema."""
    id: int
    title: str
    genres: Optional[str] = None
    description: Optional[str] = None
    overview: Optional[str] = None
    release_date: Optional[str] = None
    runtime: Optional[int] = None
    rating: Optional[float] = None
    
    class Config:
        schema_extra = {
            "example": {
                "id": 1,
                "title": "The Shawshank Redemption",
                "genres": "Drama",
                "description": "Two imprisoned men bond over a number of years...",
                "release_date": "1994-09-22",
                "runtime": 142,
                "rating": 9.3
            }
        }


class RecommendationRequest(BaseModel):
    """Request schema for movie recommendations."""
    user_id: int = Field(..., description="User ID to get recommendations for")
    n_recommendations: int = Field(10, ge=1, le=100, description="Number of recommendations to return")
    
    class Config:
        schema_extra = {
            "example": {
                "user_id": 1,
                "n_recommendations": 10
            }
        }


class RecommendedMovie(BaseModel):
    """Schema for a recommended movie."""
    movie_id: int
    title: str
    genres: Optional[str] = None
    score: float = Field(..., description="Recommendation score")
    
    class Config:
        schema_extra = {
            "example": {
                "movie_id": 1,
                "title": "The Shawshank Redemption",
                "genres": "Drama",
                "score": 0.95
            }
        }


class RecommendationResponse(BaseModel):
    """Response schema for movie recommendations."""
    user_id: int
    recommendations: List[RecommendedMovie]
    
    class Config:
        schema_extra = {
            "example": {
                "user_id": 1,
                "recommendations": [
                    {
                        "movie_id": 1,
                        "title": "The Shawshank Redemption",
                        "genres": "Drama",
                        "score": 0.95
                    }
                ]
            }
        }


class SimilarMovie(BaseModel):
    """Schema for a similar movie."""
    movie_id: int
    title: str
    genres: Optional[str] = None
    similarity: float = Field(..., description="Similarity score")
    
    class Config:
        schema_extra = {
            "example": {
                "movie_id": 1,
                "title": "The Shawshank Redemption",
                "genres": "Drama",
                "similarity": 0.85
            }
        }


class UserRating(BaseModel):
    """Schema for a user rating."""
    user_id: int
    movie_id: int
    rating: float = Field(..., ge=1.0, le=5.0, description="Rating value (1-5)")
    timestamp: Optional[datetime] = None
    
    class Config:
        schema_extra = {
            "example": {
                "user_id": 1,
                "movie_id": 1,
                "rating": 4.5,
                "timestamp": "2023-01-01T12:00:00Z"
            }
        }


class UserProfile(BaseModel):
    """Schema for a user profile."""
    user_id: int
    username: Optional[str] = None
    email: Optional[str] = None
    preferences: Optional[dict] = None
    created_at: Optional[datetime] = None
    
    class Config:
        schema_extra = {
            "example": {
                "user_id": 1,
                "username": "john_doe",
                "email": "john@example.com",
                "preferences": {"favorite_genres": ["Drama", "Action"]},
                "created_at": "2023-01-01T12:00:00Z"
            }
        }


class SearchQuery(BaseModel):
    """Schema for movie search queries."""
    query: str = Field(..., min_length=1, description="Search query string")
    genres: Optional[List[str]] = None
    min_rating: Optional[float] = Field(None, ge=0.0, le=10.0)
    max_rating: Optional[float] = Field(None, ge=0.0, le=10.0)
    year_from: Optional[int] = Field(None, ge=1900, le=2030)
    year_to: Optional[int] = Field(None, ge=1900, le=2030)
    limit: int = Field(20, ge=1, le=100)
    offset: int = Field(0, ge=0)
    
    class Config:
        schema_extra = {
            "example": {
                "query": "action adventure",
                "genres": ["Action", "Adventure"],
                "min_rating": 7.0,
                "year_from": 2000,
                "year_to": 2020,
                "limit": 20,
                "offset": 0
            }
        }


class SearchResult(BaseModel):
    """Schema for search results."""
    query: str
    total_results: int
    results: List[Movie]
    
    class Config:
        schema_extra = {
            "example": {
                "query": "action adventure",
                "total_results": 150,
                "results": [
                    {
                        "id": 1,
                        "title": "The Shawshank Redemption",
                        "genres": "Drama",
                        "rating": 9.3
                    }
                ]
            }
        }


class ModelInfo(BaseModel):
    """Schema for model information."""
    model_name: str
    model_type: str
    version: str
    status: str
    last_updated: Optional[datetime] = None
    performance_metrics: Optional[dict] = None
    
    class Config:
        schema_extra = {
            "example": {
                "model_name": "ALS_Collaborative_Filtering",
                "model_type": "Collaborative Filtering",
                "version": "1.0.0",
                "status": "active",
                "last_updated": "2023-01-01T12:00:00Z",
                "performance_metrics": {
                    "rmse": 0.85,
                    "mae": 0.65,
                    "precision_at_k": 0.72
                }
            }
        }


class SystemStatus(BaseModel):
    """Schema for system status."""
    status: str
    version: str
    uptime: Optional[str] = None
    models_loaded: dict
    total_movies: int
    total_users: Optional[int] = None
    last_model_update: Optional[datetime] = None
    
    class Config:
        schema_extra = {
            "example": {
                "status": "healthy",
                "version": "1.0.0",
                "uptime": "2h 15m",
                "models_loaded": {
                    "als_model": True,
                    "text_embeddings": True,
                    "tfidf_features": True
                },
                "total_movies": 10000,
                "total_users": 50000,
                "last_model_update": "2023-01-01T12:00:00Z"
            }
        }


class ErrorResponse(BaseModel):
    """Schema for error responses."""
    error: str
    detail: Optional[str] = None
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    
    class Config:
        schema_extra = {
            "example": {
                "error": "User not found",
                "detail": "User with ID 999 does not exist in the system",
                "timestamp": "2023-01-01T12:00:00Z"
            }
        }

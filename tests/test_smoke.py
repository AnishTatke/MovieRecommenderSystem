"""Smoke tests for the Movie Recommender System."""

import pytest
import sys
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


class TestProjectStructure:
    """Test that the project structure is correct."""

    def test_src_directory_exists(self):
        """Test that src directory exists."""
        src_path = Path(__file__).parent.parent / "src"
        assert src_path.exists(), "src directory should exist"
        assert src_path.is_dir(), "src should be a directory"

    def test_config_files_exist(self):
        """Test that configuration files exist."""
        conf_path = Path(__file__).parent.parent / "conf"
        assert conf_path.exists(), "conf directory should exist"
        
        required_configs = ["config.yaml", "paths.yaml", "models.yaml"]
        for config_file in required_configs:
            config_path = conf_path / config_file
            assert config_path.exists(), f"{config_file} should exist"

    def test_requirements_exist(self):
        """Test that requirements files exist."""
        project_root = Path(__file__).parent.parent
        
        requirements_files = ["requirements.txt", "environment.yml", "pyproject.toml"]
        for req_file in requirements_files:
            req_path = project_root / req_file
            assert req_path.exists(), f"{req_file} should exist"

    def test_docker_files_exist(self):
        """Test that Docker files exist."""
        docker_path = Path(__file__).parent.parent / "docker"
        assert docker_path.exists(), "docker directory should exist"
        
        docker_files = ["Dockerfile.api", "docker-compose.yml"]
        for docker_file in docker_files:
            file_path = docker_path / docker_file
            assert file_path.exists(), f"{docker_file} should exist"


class TestPythonImports:
    """Test that Python modules can be imported."""

    def test_data_module_import(self):
        """Test that data module can be imported."""
        try:
            from data import loaders, id_mapping
            assert True
        except ImportError as e:
            pytest.fail(f"Failed to import data module: {e}")

    def test_features_module_import(self):
        """Test that features module can be imported."""
        try:
            from features import text_embeddings, tfidf
            assert True
        except ImportError as e:
            pytest.fail(f"Failed to import features module: {e}")

    def test_cf_module_import(self):
        """Test that collaborative filtering module can be imported."""
        try:
            from cf import train_als, train_lightfm, inference
            assert True
        except ImportError as e:
            pytest.fail(f"Failed to import cf module: {e}")

    def test_hybrid_module_import(self):
        """Test that hybrid module can be imported."""
        try:
            from hybrid import blend, candidate_gen, rerank_lgbm
            assert True
        except ImportError as e:
            pytest.fail(f"Failed to import hybrid module: {e}")

    def test_eval_module_import(self):
        """Test that evaluation module can be imported."""
        try:
            from eval import splits, metrics
            assert True
        except ImportError as e:
            pytest.fail(f"Failed to import eval module: {e}")

    def test_serve_module_import(self):
        """Test that serve module can be imported."""
        try:
            from serve import app, schemas
            assert True
        except ImportError as e:
            pytest.fail(f"Failed to import serve module: {e}")


class TestConfiguration:
    """Test configuration loading."""

    def test_config_loading(self):
        """Test that configuration can be loaded."""
        try:
            import yaml
            from omegaconf import OmegaConf
            
            config_path = Path(__file__).parent.parent / "conf" / "config.yaml"
            with open(config_path, 'r') as f:
                config = yaml.safe_load(f)
            
            # Test basic config structure
            assert 'data' in config, "Config should have data section"
            assert 'models' in config, "Config should have models section"
            assert 'features' in config, "Config should have features section"
            
        except Exception as e:
            pytest.fail(f"Failed to load configuration: {e}")

    def test_paths_config(self):
        """Test that paths configuration can be loaded."""
        try:
            import yaml
            
            paths_path = Path(__file__).parent.parent / "conf" / "paths.yaml"
            with open(paths_path, 'r') as f:
                paths = yaml.safe_load(f)
            
            # Test basic paths structure
            assert 'paths' in paths, "Paths config should have paths section"
            assert 'data' in paths['paths'], "Paths should have data section"
            assert 'models' in paths['paths'], "Paths should have models section"
            
        except Exception as e:
            pytest.fail(f"Failed to load paths configuration: {e}")


class TestBasicFunctionality:
    """Test basic functionality of the system."""

    def test_import_ml_libraries(self):
        """Test that ML libraries can be imported."""
        try:
            import numpy as np
            import pandas as pd
            import sklearn
            assert True
        except ImportError as e:
            pytest.fail(f"Failed to import ML libraries: {e}")

    def test_import_recommendation_libraries(self):
        """Test that recommendation libraries can be imported."""
        try:
            # These might not be installed in all environments
            # Just test that the imports don't crash
            try:
                import implicit
            except ImportError:
                pass  # Optional dependency
            
            try:
                import lightfm
            except ImportError:
                pass  # Optional dependency
            
            try:
                import surprise
            except ImportError:
                pass  # Optional dependency
            
            assert True
        except Exception as e:
            pytest.fail(f"Failed to import recommendation libraries: {e}")

    def test_import_web_framework(self):
        """Test that web framework can be imported."""
        try:
            import fastapi
            import uvicorn
            assert True
        except ImportError as e:
            pytest.fail(f"Failed to import web framework: {e}")


if __name__ == "__main__":
    # Run basic tests
    pytest.main([__file__, "-v"])

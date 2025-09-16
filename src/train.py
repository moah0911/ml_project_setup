import os
import sys
import pandas as pd
import numpy as np
import yaml
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
import joblib
import json
from typing import Dict, Any, Tuple

# Add project root to Python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from exception.execptions import MLProjectException


class ModelTrainer:
    """
    Class for training and comparing multiple ML models.
    """

    def __init__(self, data: pd.DataFrame, config_path: str = "configure/config.yaml"):
        self.data = data.copy()
        self.config = self.load_config(config_path)
        self.models = {}
        self.best_model = None
        self.best_score = 0
        self.results = {}

    def load_config(self, config_path: str) -> Dict[str, Any]:
        """
        Load model configuration from YAML file.
        """
        try:
            with open(config_path, 'r') as file:
                config = yaml.safe_load(file)
            return config
        except Exception as e:
            raise MLProjectException(
                error_message="Error loading config file",
                error_detail=e
            )

    def prepare_data(self, test_size: float = 0.3, random_state: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        """
        Prepare data for training by splitting into train/test sets.
        """
        try:
            print("📊 Preparing data for training...")

            # Separate features and target
            X = self.data.drop('is_safe', axis=1)
            y = self.data['is_safe']

            # Split the data
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=random_state, stratify=y
            )

            print(f"✅ Data split completed:")
            print(f"   Training set: {X_train.shape[0]} samples")
            print(f"   Test set: {X_test.shape[0]} samples")
            print(f"   Features: {X_train.shape[1]}")

            return X_train, X_test, y_train, y_test

        except Exception as e:
            raise MLProjectException(
                error_message="Error preparing data",
                error_detail=e
            )

    def get_model_from_config(self, model_name: str):
        """
        Create model instance from configuration.
        """
        try:
            # Models are under 'model_selection' key
            if 'model_selection' not in self.config or model_name not in self.config['model_selection']:
                raise ValueError(f"Model {model_name} not found in config under model_selection")

            model_config = self.config['model_selection'][model_name]
            module_name = model_config['module']
            class_name = model_config['class']
            params = model_config.get('params', {})

            # Import the module dynamically
            module = __import__(module_name, fromlist=[class_name])
            model_class = getattr(module, class_name)

            # Create model instance
            model = model_class(**params)
            return model, model_config.get('search_param_grid', {})

        except Exception as e:
            raise MLProjectException(
                error_message=f"Error creating model {model_name}",
                error_detail=e
            )

    def train_single_model(self, model_name: str, X_train: pd.DataFrame, y_train: pd.Series,
                          X_test: pd.DataFrame, y_test: pd.Series) -> Dict[str, Any]:
        """
        Train a single model with hyperparameter tuning.
        """
        try:
            print(f"🔧 Training {model_name}...")

            # Get model and parameters
            model, param_grid = self.get_model_from_config(model_name)

            # Perform grid search
            grid_search = GridSearchCV(
                estimator=model,
                param_grid=param_grid,
                cv=self.config['grid_search']['params']['cv'],
                verbose=self.config['grid_search']['params']['verbose'],
                scoring='accuracy',
                n_jobs=-1
            )

            # Fit the model
            grid_search.fit(X_train, y_train)

            # Get best model
            best_model = grid_search.best_estimator_
            best_params = grid_search.best_params_
            best_cv_score = grid_search.best_score_

            # Make predictions
            y_pred = best_model.predict(X_test)

            # Calculate metrics
            accuracy = accuracy_score(y_test, y_pred)
            precision = precision_score(y_test, y_pred, average='weighted')
            recall = recall_score(y_test, y_pred, average='weighted')
            f1 = f1_score(y_test, y_pred, average='weighted')

            # Confusion matrix
            cm = confusion_matrix(y_test, y_pred)

            # Classification report
            class_report = classification_report(y_test, y_pred, output_dict=True)

            model_results = {
                'model_name': model_name,
                'best_params': best_params,
                'best_cv_score': best_cv_score,
                'test_accuracy': accuracy,
                'test_precision': precision,
                'test_recall': recall,
                'test_f1': f1,
                'confusion_matrix': cm.tolist(),
                'classification_report': class_report,
                'model': best_model
            }

            print(f"✅ {model_name} training completed!")
            print(f"   Best CV Score: {best_cv_score:.4f}")
            print(f"   Test Accuracy: {accuracy:.4f}")
            print(f"   Best Parameters: {best_params}")

            return model_results

        except Exception as e:
            raise MLProjectException(
                error_message=f"Error training model {model_name}",
                error_detail=e
            )

    def train_all_models(self, X_train: pd.DataFrame, y_train: pd.Series,
                        X_test: pd.DataFrame, y_test: pd.Series) -> Dict[str, Dict[str, Any]]:
        """
        Train all models specified in config and compare performance.
        """
        try:
            print("🚀 Starting model training pipeline...")
            print("=" * 50)

            results = {}
            # Models are under 'model_selection' key
            if 'model_selection' in self.config:
                model_names = list(self.config['model_selection'].keys())
            else:
                model_names = [key for key in self.config.keys() if key.startswith('module_')]

            print(f"📋 Found {len(model_names)} models to train: {model_names}")

            for model_name in model_names:
                try:
                    model_results = self.train_single_model(
                        model_name, X_train, y_train, X_test, y_test
                    )
                    results[model_name] = model_results

                    # Track best model
                    if model_results['test_accuracy'] > self.best_score:
                        self.best_score = model_results['test_accuracy']
                        self.best_model = model_results['model']
                        self.best_model_name = model_name

                except Exception as e:
                    print(f"❌ Failed to train {model_name}: {e}")
                    continue

            self.results = results

            # Set best model name if results exist
            if results and not hasattr(self, 'best_model_name'):
                best_accuracy = 0
                best_name = None
                for name, result in results.items():
                    if result['test_accuracy'] > best_accuracy:
                        best_accuracy = result['test_accuracy']
                        best_name = name
                        self.best_model = result['model']
                        self.best_score = best_accuracy
                self.best_model_name = best_name

            return results

        except Exception as e:
            raise MLProjectException(
                error_message="Error in model training pipeline",
                error_detail=e
            )

    def get_best_model(self):
        """
        Return the best performing model.
        """
        return self.best_model, self.best_model_name, self.best_score

    def save_models(self, save_dir: str = "artifacts/models"):
        """
        Save trained models and results.
        """
        try:
            os.makedirs(save_dir, exist_ok=True)

            # Save best model
            if self.best_model:
                model_path = os.path.join(save_dir, f"{self.best_model_name}_best.pkl")
                joblib.dump(self.best_model, model_path)
                print(f"💾 Best model saved: {model_path}")

            # Save all models
            for model_name, result in self.results.items():
                model_path = os.path.join(save_dir, f"{model_name}.pkl")
                joblib.dump(result['model'], model_path)

            # Save results summary
            results_summary = {}
            for model_name, result in self.results.items():
                results_summary[model_name] = {
                    'best_params': result['best_params'],
                    'best_cv_score': result['best_cv_score'],
                    'test_accuracy': result['test_accuracy'],
                    'test_precision': result['test_precision'],
                    'test_recall': result['test_recall'],
                    'test_f1': result['test_f1']
                }

            results_path = os.path.join(save_dir, "training_results.json")
            with open(results_path, 'w') as f:
                json.dump(results_summary, f, indent=4, default=str)

            print(f"💾 Training results saved: {results_path}")

        except Exception as e:
            raise MLProjectException(
                error_message="Error saving models",
                error_detail=e
            )

    def save_scaler(self, scaler, save_dir: str = "artifacts/models"):
        """
        Save the feature scaler.
        """
        try:
            os.makedirs(save_dir, exist_ok=True)
            scaler_path = os.path.join(save_dir, "scaler.pkl")
            joblib.dump(scaler, scaler_path)
            print(f"💾 Scaler saved: {scaler_path}")
        except Exception as e:
            print(f"❌ Error saving scaler: {e}")
            raise MLProjectException(
                error_message="Error saving scaler",
                error_detail=e
            )

    def print_comparison_table(self):
        """
        Print a comparison table of all models.
        """
        try:
            print("\n📊 MODEL COMPARISON TABLE")
            print("=" * 80)
            print("<20")
            print("-" * 80)

            for model_name, result in self.results.items():
                # Clean up model name for display
                display_name = model_name.replace('_model', '').replace('_', ' ').title()
                print("<20")

            print("=" * 80)
            print(f"🏆 BEST MODEL: {self.best_model_name.replace('_model', '').replace('_', ' ').title()} (Accuracy: {self.best_score:.4f})")

        except Exception as e:
            raise MLProjectException(
                error_message="Error printing comparison table",
                error_detail=e
            )


if __name__ == "__main__":
    try:
        from src.data_ingestion import DataIngestion
        from src.data_cleaning import DataCleaning
        from src.feature_engineering import FeatureEngineering

        # Load, clean and process data
        file_path = os.path.join("data", "raw_data", "project_data.csv")
        raw_data = DataIngestion(file_path).load_data()
        cleaner = DataCleaning(raw_data)
        cleaned_data = cleaner.clean_data()

        feature_engineer = FeatureEngineering(cleaned_data)
        processed_data, scaler = feature_engineer.process_features()

        # Train models
        trainer = ModelTrainer(processed_data)
        X_train, X_test, y_train, y_test = trainer.prepare_data()

        # Train all models
        results = trainer.train_all_models(X_train, y_train, X_test, y_test)

        # Print comparison
        trainer.print_comparison_table()

        # Save models and scaler
        trainer.save_models()
        if scaler:
            trainer.save_scaler(scaler)

        print("✅ Model training pipeline completed!")
        print(f"🎯 Best model: {trainer.best_model_name} with accuracy: {trainer.best_score:.4f}")

    except MLProjectException as e:
        print(f"❌ Error: {e}")
    except Exception as e:
        print(f"❌ Unexpected error: {e}")
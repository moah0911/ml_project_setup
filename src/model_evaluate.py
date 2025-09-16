import os
import sys
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_curve, auc,
    precision_recall_curve, average_precision_score
)
import joblib
import json
from typing import Dict, Any, Tuple, List

# Add project root to Python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from exception.execptions import MLProjectException


class ModelEvaluator:
    """
    Comprehensive model evaluation and comparison class.
    """

    def __init__(self, models_dir: str = "artifacts/models", plots_dir: str = "artifacts/plots"):
        self.models_dir = models_dir
        self.plots_dir = plots_dir
        self.models = {}
        self.results = {}

        # Create directories if they don't exist
        os.makedirs(plots_dir, exist_ok=True)

        # Set style for better looking plots
        plt.style.use('default')
        sns.set_palette("husl")

    def load_models(self) -> Dict[str, Any]:
        """
        Load all trained models from the models directory.
        """
        try:
            print("🔧 Loading trained models...")

            if not os.path.exists(self.models_dir):
                raise FileNotFoundError(f"Models directory not found: {self.models_dir}")

            models = {}
            for file_name in os.listdir(self.models_dir):
                if file_name.endswith('.pkl') and not file_name.endswith('_best.pkl'):
                    model_path = os.path.join(self.models_dir, file_name)
                    model_name = file_name.replace('.pkl', '')

                    try:
                        model = joblib.load(model_path)
                        models[model_name] = model
                        print(f"✅ Loaded model: {model_name}")
                    except Exception as e:
                        print(f"❌ Failed to load {model_name}: {e}")

            self.models = models
            return models

        except Exception as e:
            raise MLProjectException(
                error_message="Error loading models",
                error_detail=e
            )

    def load_training_results(self) -> Dict[str, Any]:
        """
        Load training results from JSON file.
        """
        try:
            results_path = os.path.join(self.models_dir, "training_results.json")
            if os.path.exists(results_path):
                with open(results_path, 'r') as f:
                    results = json.load(f)
                print("✅ Loaded training results")
                return results
            else:
                print("⚠️ Training results file not found")
                return {}
        except Exception as e:
            print(f"❌ Error loading training results: {e}")
            return {}

    def evaluate_single_model(self, model_name: str, model: Any,
                             X_test: pd.DataFrame, y_test: pd.Series) -> Dict[str, Any]:
        """
        Evaluate a single model with comprehensive metrics.
        """
        try:
            print(f"📊 Evaluating {model_name}...")

            # Make predictions
            y_pred = model.predict(X_test)

            # Get prediction probabilities if available
            y_pred_proba = None
            if hasattr(model, 'predict_proba'):
                y_pred_proba = model.predict_proba(X_test)[:, 1]

            # Calculate basic metrics
            accuracy = accuracy_score(y_test, y_pred)
            precision = precision_score(y_test, y_pred, average='weighted')
            recall = recall_score(y_test, y_pred, average='weighted')
            f1 = f1_score(y_test, y_pred, average='weighted')

            # Confusion matrix
            cm = confusion_matrix(y_test, y_pred)

            # Classification report
            class_report = classification_report(y_test, y_pred, output_dict=True)

            # ROC-AUC if probabilities available
            roc_auc = None
            if y_pred_proba is not None:
                fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
                roc_auc = auc(fpr, tpr)
            else:
                fpr, tpr = None, None

            # Precision-Recall curve
            pr_auc = None
            if y_pred_proba is not None:
                precision_curve, recall_curve, _ = precision_recall_curve(y_test, y_pred_proba)
                pr_auc = average_precision_score(y_test, y_pred_proba)
            else:
                precision_curve, recall_curve = None, None

            evaluation_results = {
                'model_name': model_name,
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1_score': f1,
                'confusion_matrix': cm.tolist(),
                'classification_report': class_report,
                'roc_auc': roc_auc,
                'pr_auc': pr_auc,
                'fpr': fpr.tolist() if fpr is not None else None,
                'tpr': tpr.tolist() if tpr is not None else None,
                'precision_curve': precision_curve.tolist() if precision_curve is not None else None,
                'recall_curve': recall_curve.tolist() if recall_curve is not None else None,
                'predictions': y_pred.tolist(),
                'probabilities': y_pred_proba.tolist() if y_pred_proba is not None else None
            }

            print(".4f")
            return evaluation_results

        except Exception as e:
            raise MLProjectException(
                error_message=f"Error evaluating model {model_name}",
                error_detail=e
            )

    def evaluate_all_models(self, X_test: pd.DataFrame, y_test: pd.Series) -> Dict[str, Dict[str, Any]]:
        """
        Evaluate all loaded models.
        """
        try:
            print("🚀 Starting comprehensive model evaluation...")
            print("=" * 50)

            if not self.models:
                self.load_models()

            if not self.models:
                raise ValueError("No models loaded for evaluation")

            results = {}
            for model_name, model in self.models.items():
                try:
                    model_results = self.evaluate_single_model(
                        model_name, model, X_test, y_test
                    )
                    results[model_name] = model_results

                except Exception as e:
                    print(f"❌ Failed to evaluate {model_name}: {e}")
                    continue

            self.results = results
            return results

        except Exception as e:
            raise MLProjectException(
                error_message="Error in model evaluation pipeline",
                error_detail=e
            )

    def plot_confusion_matrices(self):
        """
        Create confusion matrix plots for all models.
        """
        try:
            if not self.results:
                raise ValueError("No evaluation results available")

            n_models = len(self.results)
            n_cols = 2
            n_rows = (n_models + n_cols - 1) // n_cols

            fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 5*n_rows))
            fig.suptitle('Confusion Matrices - All Models', fontsize=16, fontweight='bold')

            for i, (model_name, result) in enumerate(self.results.items()):
                row = i // n_cols
                col = i % n_cols

                if n_rows == 1:
                    ax = axes[col]
                else:
                    ax = axes[row, col]

                cm = np.array(result['confusion_matrix'])
                sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                           xticklabels=['Not Safe', 'Safe'],
                           yticklabels=['Not Safe', 'Safe'])
                ax.set_title(f'{model_name}\nAccuracy: {result["accuracy"]:.4f}')
                ax.set_ylabel('True Label')
                ax.set_xlabel('Predicted Label')

            plt.tight_layout()

            plot_path = os.path.join(self.plots_dir, 'confusion_matrices.png')
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
            print(f"💾 Saved confusion matrices to: {plot_path}")

            plt.show()

        except Exception as e:
            print(f"❌ Error plotting confusion matrices: {e}")

    def plot_roc_curves(self):
        """
        Plot ROC curves for all models.
        """
        try:
            if not self.results:
                raise ValueError("No evaluation results available")

            plt.figure(figsize=(10, 8))

            for model_name, result in self.results.items():
                if result['fpr'] is not None and result['tpr'] is not None:
                    fpr = np.array(result['fpr'])
                    tpr = np.array(result['tpr'])
                    roc_auc = result['roc_auc']

                    plt.plot(fpr, tpr, label='.3f')
            plt.plot([0, 1], [0, 1], 'k--', alpha=0.7, label='Random Classifier')
            plt.xlabel('False Positive Rate')
            plt.ylabel('True Positive Rate')
            plt.title('ROC Curves - Model Comparison')
            plt.legend()
            plt.grid(True, alpha=0.3)

            plot_path = os.path.join(self.plots_dir, 'roc_curves.png')
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
            print(f"💾 Saved ROC curves to: {plot_path}")

            plt.show()

        except Exception as e:
            print(f"❌ Error plotting ROC curves: {e}")

    def plot_metrics_comparison(self):
        """
        Create bar plots comparing model metrics.
        """
        try:
            if not self.results:
                raise ValueError("No evaluation results available")

            metrics = ['accuracy', 'precision', 'recall', 'f1_score']
            metric_names = ['Accuracy', 'Precision', 'Recall', 'F1-Score']

            model_names = list(self.results.keys())
            n_models = len(model_names)

            fig, axes = plt.subplots(2, 2, figsize=(15, 12))
            fig.suptitle('Model Performance Metrics Comparison', fontsize=16, fontweight='bold')

            for i, (metric, name) in enumerate(zip(metrics, metric_names)):
                row = i // 2
                col = i % 2
                ax = axes[row, col]

                values = [self.results[model][metric] for model in model_names]
                bars = ax.bar(model_names, values, alpha=0.8)

                ax.set_title(f'{name} Comparison')
                ax.set_ylabel(name)
                ax.set_ylim(0, 1)

                # Add value labels on bars
                for bar, value in zip(bars, values):
                    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                           '.3f', ha='center', va='bottom')

                plt.setp(ax.get_xticklabels(), rotation=45, ha='right')

            plt.tight_layout()

            plot_path = os.path.join(self.plots_dir, 'metrics_comparison.png')
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
            print(f"💾 Saved metrics comparison to: {plot_path}")

            plt.show()

        except Exception as e:
            print(f"❌ Error plotting metrics comparison: {e}")

    def generate_evaluation_report(self):
        """
        Generate a comprehensive evaluation report.
        """
        try:
            print("\n📋 COMPREHENSIVE MODEL EVALUATION REPORT")
            print("=" * 60)

            if not self.results:
                print("❌ No evaluation results available")
                return

            # Overall summary
            print("🏆 MODEL PERFORMANCE SUMMARY")
            print("-" * 40)

            summary_data = []
            for model_name, result in self.results.items():
                # Clean up model name for display
                display_name = model_name.replace('_model', '').replace('_', ' ').title()
                summary_data.append({
                    'Model': display_name,
                    'Accuracy': result['accuracy'],
                    'Precision': result['precision'],
                    'Recall': result['recall'],
                    'F1-Score': result['f1_score'],
                    'ROC-AUC': result['roc_auc'] if result['roc_auc'] else 'N/A'
                })

            summary_df = pd.DataFrame(summary_data)
            summary_df = summary_df.sort_values('Accuracy', ascending=False)

            print(summary_df.to_string(index=False, float_format='%.4f'))
            print()

            # Best model identification
            best_model = summary_df.iloc[0]['Model']
            best_accuracy = summary_df.iloc[0]['Accuracy']
            print(f"🏆 BEST PERFORMING MODEL: {best_model}")
            print(f"   Best Accuracy: {best_accuracy:.1f}")
            # Detailed metrics for each model
            print("\n📊 DETAILED METRICS BY MODEL")
            print("-" * 35)

            for model_name, result in self.results.items():
                # Clean up model name for display
                display_name = model_name.replace('_model', '').replace('_', ' ').title()
                print(f"\n🔍 {display_name}")
                print("-" * (len(display_name) + 10))

                # Basic metrics
                print("   Basic Metrics:")
                print(f"   • Accuracy: {result['accuracy']:.4f}")
                print(f"   • Precision: {result['precision']:.4f}")
                print(f"   • F1-Score: {result['f1_score']:.4f}")
                # Confusion matrix interpretation
                cm = np.array(result['confusion_matrix'])
                tn, fp, fn, tp = cm.ravel()

                print(f"\n   Confusion Matrix Interpretation:")
                print(f"   • True Positives (Safe correctly identified): {tp}")
                print(f"   • True Negatives (Not Safe correctly identified): {tn}")
                print(f"   • False Positives (Safe misclassified as Not Safe): {fp}")
                print(f"   • False Negatives (Not Safe misclassified as Safe): {fn}")

                # ROC-AUC if available
                if result['roc_auc']:
                    print(f"   • ROC-AUC: {result['roc_auc']:.4f}")
                if result['pr_auc']:
                    print(f"   • PR-AUC: {result['pr_auc']:.4f}")
            # Recommendations
            print("💡 RECOMMENDATIONS")
            print("-" * 20)
            print(f"1. 🏆 Deploy {best_model} as the primary model")
            print("2. 📈 Consider ensemble methods combining top performers")
            print("3. 🔍 Investigate misclassifications to improve model performance")
            print("4. 📊 Monitor model performance on new data regularly")
            print("5. 📊 Consider hyperparameter tuning for top models")

        except Exception as e:
            raise MLProjectException(
                error_message="Error generating evaluation report",
                error_detail=e
            )

    def run_full_evaluation(self, X_test: pd.DataFrame, y_test: pd.Series):
        """
        Run complete evaluation pipeline with all visualizations and reports.
        """
        try:
            print("🚀 STARTING COMPREHENSIVE MODEL EVALUATION")
            print("=" * 50)

            # Load models and evaluate
            self.evaluate_all_models(X_test, y_test)

            # Generate visualizations
            print("\n📈 Generating evaluation plots...")
            self.plot_confusion_matrices()
            self.plot_roc_curves()
            self.plot_metrics_comparison()

            # Generate report
            self.generate_evaluation_report()

            print("\n✅ Model evaluation completed!")
            print(f"📊 All plots saved to: {self.plots_dir}/")

        except Exception as e:
            raise MLProjectException(
                error_message="Error in full evaluation pipeline",
                error_detail=e
            )


if __name__ == "__main__":
    try:
        from src.data_ingestion import DataIngestion
        from src.data_cleaning import DataCleaning
        from src.feature_engineering import FeatureEngineering

        # Load, clean and process data (same as training)
        file_path = os.path.join("data", "raw_data", "project_data.csv")
        raw_data = DataIngestion(file_path).load_data()
        cleaner = DataCleaning(raw_data)
        cleaned_data = cleaner.clean_data()

        feature_engineer = FeatureEngineering(cleaned_data)
        processed_data, _ = feature_engineer.process_features()

        # Split data for evaluation (same split as training)
        from sklearn.model_selection import train_test_split
        X = processed_data.drop('is_safe', axis=1)
        y = processed_data['is_safe']
        _, X_test, _, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

        # Run comprehensive evaluation
        evaluator = ModelEvaluator()
        evaluator.run_full_evaluation(X_test, y_test)

    except MLProjectException as e:
        print(f"❌ Error: {e}")
    except Exception as e:
        print(f"❌ Unexpected error: {e}")
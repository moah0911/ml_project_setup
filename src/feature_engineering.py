import os
import sys
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler

# Add project root to Python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from exception.execptions import MLProjectException


class FeatureEngineering:
    """
    Class for feature engineering and data transformation.
    """

    def __init__(self, data: pd.DataFrame):
        self.data = data.copy()
        self.scaler = None

        # Safety thresholds for each contaminant
        self.thresholds = {
            'aluminium': 2.8,
            'ammonia': 32.5,
            'arsenic': 0.01,
            'barium': 2,
            'cadmium': 0.005,
            'chloramine': 4,
            'chromium': 0.1,
            'copper': 1.3,
            'flouride': 1.5,  # Note: column name has typo in data
            'bacteria': 0,
            'viruses': 0,
            'lead': 0.015,
            'nitrates': 10,
            'nitrites': 1,
            'mercury': 0.002,
            'perchlorate': 56,
            'radium': 5,
            'selenium': 0.5,
            'silver': 0.1,
            'uranium': 0.3
        }

    def create_threshold_features(self):
        """
        Create binary features indicating if contaminant levels exceed safety thresholds.
        """
        try:
            threshold_features = []

            for contaminant, threshold in self.thresholds.items():
                if contaminant in self.data.columns:
                    feature_name = f"{contaminant}_high"
                    self.data[feature_name] = (self.data[contaminant] > threshold).astype(int)
                    threshold_features.append(feature_name)
                    print(f"✅ Created threshold feature: {feature_name} (threshold: {threshold})")

            return self.data, threshold_features

        except Exception as e:
            raise MLProjectException(
                error_message="Error creating threshold features",
                error_detail=e
            )

    def create_interaction_features(self):
        """
        Create interaction features between related chemicals.
        """
        try:
            # Nitrates + Nitrites interaction
            if 'nitrates' in self.data.columns and 'nitrites' in self.data.columns:
                self.data['nitrates_nitrites_sum'] = self.data['nitrates'] + self.data['nitrites']
                self.data['nitrates_nitrites_ratio'] = self.data['nitrates'] / (self.data['nitrites'] + 1e-6)  # Avoid division by zero

            # Heavy metals interaction
            heavy_metals = ['lead', 'mercury', 'cadmium', 'arsenic']
            available_metals = [metal for metal in heavy_metals if metal in self.data.columns]

            if len(available_metals) > 1:
                self.data['heavy_metals_sum'] = self.data[available_metals].sum(axis=1)
                self.data['heavy_metals_mean'] = self.data[available_metals].mean(axis=1)

            return self.data

        except Exception as e:
            raise MLProjectException(
                error_message="Error creating interaction features",
                error_detail=e
            )

    def handle_outliers(self, method='iqr', threshold=1.5):
        """
        Handle outliers using IQR method or z-score method.
        """
        try:
            numeric_cols = self.data.select_dtypes(include=[np.number]).columns
            numeric_cols = [col for col in numeric_cols if col != 'is_safe']

            if method == 'iqr':
                for col in numeric_cols:
                    Q1 = self.data[col].quantile(0.25)
                    Q3 = self.data[col].quantile(0.75)
                    IQR = Q3 - Q1
                    lower_bound = Q1 - threshold * IQR
                    upper_bound = Q3 + threshold * IQR

                    # Cap outliers
                    self.data[col] = np.clip(self.data[col], lower_bound, upper_bound)

            elif method == 'zscore':
                for col in numeric_cols:
                    z_scores = np.abs((self.data[col] - self.data[col].mean()) / self.data[col].std())
                    self.data.loc[z_scores > threshold, col] = self.data[col].median()

            return self.data

        except Exception as e:
            raise MLProjectException(
                error_message="Error handling outliers",
                error_detail=e
            )

    def scale_features(self, method='standard'):
        """
        Scale numerical features using StandardScaler or MinMaxScaler.
        """
        try:
            # Separate features and target
            X = self.data.drop('is_safe', axis=1)
            y = self.data['is_safe']

            # Select only numeric columns for scaling
            numeric_cols = X.select_dtypes(include=[np.number]).columns

            if method == 'standard':
                self.scaler = StandardScaler()
            elif method == 'minmax':
                self.scaler = MinMaxScaler()

            X_scaled = X.copy()
            X_scaled[numeric_cols] = self.scaler.fit_transform(X[numeric_cols])

            # Combine scaled features with target
            self.data = pd.concat([X_scaled, y], axis=1)

            return self.data, self.scaler

        except Exception as e:
            raise MLProjectException(
                error_message="Error scaling features",
                error_detail=e
            )

    def process_features(self, create_thresholds=True, create_interactions=True,
                        handle_outliers=True, scale_features=True, scaler_method='standard'):
        """
        Complete feature engineering pipeline.
        """
        try:
            print("🔧 Starting Feature Engineering Pipeline...")

            if create_thresholds:
                print("📊 Creating threshold-based features...")
                self.data, threshold_features = self.create_threshold_features()

            if create_interactions:
                print("🔗 Creating interaction features...")
                self.data = self.create_interaction_features()

            if handle_outliers:
                print("🧹 Handling outliers...")
                self.data = self.handle_outliers()

            if scale_features:
                print("📏 Scaling features...")
                self.data, self.scaler = self.scale_features(method=scaler_method)

            print("✅ Feature engineering completed!")
            print(f"📊 Final dataset shape: {self.data.shape}")

            return self.data, self.scaler

        except Exception as e:
            raise MLProjectException(
                error_message="Error in feature engineering pipeline",
                error_detail=e
            )


if __name__ == "__main__":
    try:
        from src.data_ingestion import DataIngestion
        from src.data_cleaning import DataCleaning

        # Load and clean data
        file_path = os.path.join("data", "raw_data", "project_data.csv")
        raw_data = DataIngestion(file_path).load_data()
        cleaner = DataCleaning(raw_data)
        cleaned_data = cleaner.clean_data()

        print("🔹 Cleaned Data Sample:")
        print(cleaned_data.head())
        print(f"Data shape: {cleaned_data.shape}")

        # Feature engineering
        feature_engineer = FeatureEngineering(cleaned_data)
        processed_data, scaler = feature_engineer.process_features()

        print("\n✅ Processed Data Sample:")
        print(processed_data.head())
        print(f"Final data shape: {processed_data.shape}")

    except MLProjectException as e:
        print(f"❌ Error: {e}")

import os
import sys
import pandas as pd

# Add project root (ML_PROJECT_SEASION) to Python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from exception.execptions import MLProjectException
from src.data_ingestion import DataIngestion


class DataCleaning:
    """
    Class to clean and preprocess raw data.
    """

    def __init__(self, data: pd.DataFrame):
        self.data = data

    def clean_data(self):
        try:
            # Drop duplicates
            self.data = self.data.drop_duplicates()

            # Fix data type issues first
            # Handle ammonia column - convert to numeric and handle negative values
            self.data['ammonia'] = pd.to_numeric(self.data['ammonia'], errors='coerce')
            # Replace negative values with 0 (ammonia can't be negative)
            self.data.loc[self.data['ammonia'] < 0, 'ammonia'] = 0

            # Handle is_safe column - remove '#NUM!' and convert to int
            self.data = self.data[self.data['is_safe'] != '#NUM!']
            self.data['is_safe'] = self.data['is_safe'].astype(int)

            # Handle missing values
            for col in self.data.columns:
                if self.data[col].dtype == "object":
                    self.data[col].fillna(self.data[col].mode()[0], inplace=True)
                else:
                    self.data[col].fillna(self.data[col].mean(), inplace=True)

            # Ensure all columns are numeric
            numeric_cols = [col for col in self.data.columns if col != 'is_safe']
            for col in numeric_cols:
                self.data[col] = pd.to_numeric(self.data[col], errors='coerce')

            return self.data

        except Exception as e:
            raise MLProjectException(
                error_message="Error while cleaning data",
                error_detail=e
            )


if __name__ == "__main__":
    try:
        file_path = os.path.join("data", "raw_data", "project_data.csv")

        # Load data
        data = DataIngestion(file_path).load_data()
        print("🔹 Raw Data:")
        print(data.head())

        # Clean data
        cleaner = DataCleaning(data)
        cleaned_data = cleaner.clean_data()
        print("\n✅ Cleaned Data:")
        print(cleaned_data.head())

    except MLProjectException as e:
        print(e)

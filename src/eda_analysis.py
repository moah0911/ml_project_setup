import os
import sys
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler

# Add project root to Python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from exception.execptions import MLProjectException


class ExploratoryDataAnalysis:
    """
    Class for comprehensive exploratory data analysis.
    """

    def __init__(self, data: pd.DataFrame, save_plots=True, plots_dir="artifacts/plots"):
        self.data = data.copy()
        self.save_plots = save_plots
        self.plots_dir = plots_dir

        # Create plots directory if it doesn't exist
        if save_plots:
            os.makedirs(plots_dir, exist_ok=True)

        # Set style for better looking plots
        plt.style.use('default')
        sns.set_palette("husl")

    def basic_info(self):
        """
        Print basic information about the dataset.
        """
        print("📊 BASIC DATASET INFORMATION")
        print("=" * 50)
        print(f"Dataset Shape: {self.data.shape}")
        print(f"Number of Features: {self.data.shape[1] - 1}")  # Excluding target
        print(f"Number of Samples: {self.data.shape[0]}")
        print()

        print("🎯 TARGET VARIABLE DISTRIBUTION")
        print("-" * 30)
        target_counts = self.data['is_safe'].value_counts()
        target_percentages = self.data['is_safe'].value_counts(normalize=True) * 100

        for value, count, percentage in zip(target_counts.index, target_counts.values, target_percentages.values):
            status = "Safe" if value == 1 else "Not Safe"
            print(f"{status} (is_safe={value}): {count} samples ({percentage:.1f}%)")
        print()

        print("🔍 MISSING VALUES")
        print("-" * 20)
        missing_values = self.data.isnull().sum()
        if missing_values.sum() == 0:
            print("✅ No missing values found!")
        else:
            print(missing_values[missing_values > 0])
        print()

    def distribution_analysis(self):
        """
        Analyze distribution of each chemical contaminant.
        """
        print("📈 DISTRIBUTION ANALYSIS")
        print("=" * 30)

        # Get numeric columns (excluding target and threshold features)
        numeric_cols = [col for col in self.data.columns
                       if self.data[col].dtype in ['int64', 'float64']
                       and col != 'is_safe'
                       and not col.endswith('_high')]

        print(f"Analyzing {len(numeric_cols)} chemical contaminants...")

        # Create subplots for distributions
        n_cols = 4
        n_rows = (len(numeric_cols) + n_cols - 1) // n_cols

        fig, axes = plt.subplots(n_rows, n_cols, figsize=(20, 5*n_rows))
        fig.suptitle('Distribution of Chemical Contaminants', fontsize=16, fontweight='bold')

        for i, col in enumerate(numeric_cols):
            row = i // n_cols
            col_pos = i % n_cols

            if n_rows == 1:
                ax = axes[col_pos]
            else:
                ax = axes[row, col_pos]

            # Plot histogram with KDE
            sns.histplot(data=self.data, x=col, ax=ax, kde=True, alpha=0.7)
            ax.set_title(f'{col.capitalize()} Distribution', fontsize=12)
            ax.set_xlabel(col.capitalize())
            ax.set_ylabel('Frequency')

            # Add statistics
            mean_val = self.data[col].mean()
            median_val = self.data[col].median()
            ax.axvline(mean_val, color='red', linestyle='--', alpha=0.7, label=f'Mean: {mean_val:.3f}')
            ax.axvline(median_val, color='green', linestyle='--', alpha=0.7, label=f'Median: {median_val:.3f}')
            ax.legend()

        plt.tight_layout()

        if self.save_plots:
            plt.savefig(os.path.join(self.plots_dir, 'chemical_distributions.png'), dpi=300, bbox_inches='tight')
            print(f"💾 Saved distribution plots to: {self.plots_dir}/chemical_distributions.png")

        plt.show()

    def correlation_analysis(self):
        """
        Create correlation heatmap and analyze relationships.
        """
        print("🔗 CORRELATION ANALYSIS")
        print("=" * 25)

        # Get numeric columns for correlation
        numeric_cols = [col for col in self.data.columns
                       if self.data[col].dtype in ['int64', 'float64']
                       and not col.endswith('_high')]

        # Calculate correlation matrix
        corr_matrix = self.data[numeric_cols].corr()

        # Create heatmap
        plt.figure(figsize=(20, 16))
        mask = np.triu(np.ones_like(corr_matrix, dtype=bool))

        sns.heatmap(corr_matrix, mask=mask, annot=True, cmap='coolwarm', center=0,
                   square=True, linewidths=0.5, cbar_kws={"shrink": 0.8},
                   fmt='.2f', annot_kws={"size": 8})

        plt.title('Correlation Heatmap of Chemical Contaminants', fontsize=16, fontweight='bold')
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)

        if self.save_plots:
            plt.savefig(os.path.join(self.plots_dir, 'correlation_heatmap.png'), dpi=300, bbox_inches='tight')
            print(f"💾 Saved correlation heatmap to: {self.plots_dir}/correlation_heatmap.png")

        plt.show()

        # Print top correlations
        print("\n🔥 TOP 10 STRONGEST CORRELATIONS:")
        print("-" * 35)
        corr_pairs = []
        for i in range(len(corr_matrix.columns)):
            for j in range(i+1, len(corr_matrix.columns)):
                corr_pairs.append((corr_matrix.columns[i], corr_matrix.columns[j], corr_matrix.iloc[i, j]))

        corr_pairs.sort(key=lambda x: abs(x[2]), reverse=True)

        for feature1, feature2, corr in corr_pairs[:10]:
            print(".3f")

    def target_comparison(self):
        """
        Compare safe vs not safe water samples.
        """
        print("🎯 SAFE VS NOT SAFE COMPARISON")
        print("=" * 32)

        # Get original chemical columns (not scaled, not threshold features)
        chemical_cols = ['aluminium', 'ammonia', 'arsenic', 'barium', 'cadmium',
                        'chloramine', 'chromium', 'copper', 'flouride', 'bacteria',
                        'viruses', 'lead', 'nitrates', 'nitrites', 'mercury',
                        'perchlorate', 'radium', 'selenium', 'silver', 'uranium']

        available_cols = [col for col in chemical_cols if col in self.data.columns]

        # Create comparison plots
        n_cols = 4
        n_rows = (len(available_cols) + n_cols - 1) // n_cols

        fig, axes = plt.subplots(n_rows, n_cols, figsize=(20, 5*n_rows))
        fig.suptitle('Chemical Levels: Safe vs Not Safe Water', fontsize=16, fontweight='bold')

        for i, col in enumerate(available_cols):
            row = i // n_cols
            col_pos = i % n_cols

            if n_rows == 1:
                ax = axes[col_pos]
            else:
                ax = axes[row, col_pos]

            # Box plot comparison
            safe_data = self.data[self.data['is_safe'] == 1][col]
            unsafe_data = self.data[self.data['is_safe'] == 0][col]

            box_data = [safe_data, unsafe_data]
            ax.boxplot(box_data, tick_labels=['Safe', 'Not Safe'])
            ax.set_title(f'{col.capitalize()} Levels', fontsize=12)
            ax.set_ylabel(f'{col.capitalize()} Level')
            ax.grid(True, alpha=0.3)

        plt.tight_layout()

        if self.save_plots:
            plt.savefig(os.path.join(self.plots_dir, 'safe_vs_unsafe_comparison.png'), dpi=300, bbox_inches='tight')
            print(f"💾 Saved comparison plots to: {self.plots_dir}/safe_vs_unsafe_comparison.png")

        plt.show()

        # Statistical comparison
        print("\n📊 STATISTICAL COMPARISON:")
        print("-" * 28)
        print("<12")
        print("-" * 56)

        for col in available_cols:
            safe_mean = self.data[self.data['is_safe'] == 1][col].mean()
            unsafe_mean = self.data[self.data['is_safe'] == 0][col].mean()
            diff = abs(safe_mean - unsafe_mean)
            print("8.4f")

    def outlier_analysis(self):
        """
        Analyze outliers in the dataset.
        """
        print("🔍 OUTLIER ANALYSIS")
        print("=" * 20)

        # Get chemical columns
        chemical_cols = ['aluminium', 'ammonia', 'arsenic', 'barium', 'cadmium',
                        'chloramine', 'chromium', 'copper', 'flouride', 'bacteria',
                        'viruses', 'lead', 'nitrates', 'nitrites', 'mercury',
                        'perchlorate', 'radium', 'selenium', 'silver', 'uranium']

        available_cols = [col for col in chemical_cols if col in self.data.columns]

        # Calculate outliers using IQR method
        outlier_summary = []

        for col in available_cols:
            Q1 = self.data[col].quantile(0.25)
            Q3 = self.data[col].quantile(0.75)
            IQR = Q3 - Q1

            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR

            outliers = self.data[(self.data[col] < lower_bound) | (self.data[col] > upper_bound)]
            outlier_count = len(outliers)
            outlier_percentage = (outlier_count / len(self.data)) * 100

            outlier_summary.append({
                'Feature': col,
                'Outlier Count': outlier_count,
                'Outlier Percentage': outlier_percentage,
                'Lower Bound': lower_bound,
                'Upper Bound': upper_bound
            })

        # Create summary DataFrame
        outlier_df = pd.DataFrame(outlier_summary)
        outlier_df = outlier_df.sort_values('Outlier Percentage', ascending=False)

        print("📋 OUTLIER SUMMARY:")
        print("-" * 80)
        print(outlier_df.to_string(index=False, float_format='%.2f'))

    def threshold_analysis(self):
        """
        Analyze threshold exceedances.
        """
        print("⚠️  THRESHOLD EXCEEDANCE ANALYSIS")
        print("=" * 35)

        # Get threshold feature columns
        threshold_cols = [col for col in self.data.columns if col.endswith('_high')]

        if not threshold_cols:
            print("❌ No threshold features found!")
            return

        # Calculate exceedance rates
        exceedance_summary = []

        for col in threshold_cols:
            contaminant = col.replace('_high', '')
            exceed_count = self.data[col].sum()
            exceed_percentage = (exceed_count / len(self.data)) * 100

            exceedance_summary.append({
                'Contaminant': contaminant,
                'Samples Exceeding': exceed_count,
                'Exceedance Rate (%)': exceed_percentage
            })

        # Create summary DataFrame
        exceedance_df = pd.DataFrame(exceedance_summary)
        exceedance_df = exceedance_df.sort_values('Exceedance Rate (%)', ascending=False)

        print("🚨 THRESHOLD EXCEEDANCE SUMMARY:")
        print("-" * 100)
        print(exceedance_df.to_string(index=False, float_format='%.2f'))

        # Visualize top exceedances
        plt.figure(figsize=(12, 8))
        top_10 = exceedance_df.head(10)
        bars = plt.barh(top_10['Contaminant'], top_10['Exceedance Rate (%)'])
        plt.xlabel('Exceedance Rate (%)')
        plt.ylabel('Contaminant')
        plt.title('Top 10 Contaminants Exceeding Safety Thresholds')
        plt.grid(True, alpha=0.3)

        # Add value labels
        for bar, rate in zip(bars, top_10['Exceedance Rate (%)']):
            plt.text(bar.get_width() + 0.1, bar.get_y() + bar.get_height()/2,
                    '.1f', ha='left', va='center')

        plt.tight_layout()

        if self.save_plots:
            plt.savefig(os.path.join(self.plots_dir, 'threshold_exceedance.png'), dpi=300, bbox_inches='tight')
            print(f"💾 Saved threshold analysis to: {self.plots_dir}/threshold_exceedance.png")

        plt.show()

    def run_full_eda(self):
        """
        Run complete EDA pipeline.
        """
        print("🚀 STARTING COMPREHENSIVE EDA")
        print("=" * 35)

        self.basic_info()
        print()

        self.distribution_analysis()
        print()

        self.correlation_analysis()
        print()

        self.target_comparison()
        print()

        self.outlier_analysis()
        print()

        self.threshold_analysis()

        print("✅ EDA COMPLETED!")
        print(f"📊 All plots saved to: {self.plots_dir}/")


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
        processed_data, _ = feature_engineer.process_features()

        # Run EDA
        eda = ExploratoryDataAnalysis(processed_data)
        eda.run_full_eda()

    except MLProjectException as e:
        print(f"❌ Error: {e}")
    except Exception as e:
        print(f"❌ Unexpected error: {e}")

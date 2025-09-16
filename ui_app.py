import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import sys
from typing import Dict, Any, Tuple

# Add project root to Python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.data_ingestion import DataIngestion
from src.data_cleaning import DataCleaning
from src.feature_engineering import FeatureEngineering
from exception.execptions import MLProjectException


class WaterQualityPredictor:
    """
    Streamlit web app for water quality prediction.
    """

    def __init__(self):
        self.models = {}
        self.scaler = None
        self.feature_names = [
            'aluminium', 'ammonia', 'arsenic', 'barium', 'cadmium',
            'chloramine', 'chromium', 'copper', 'flouride', 'bacteria',
            'viruses', 'lead', 'nitrates', 'nitrites', 'mercury',
            'perchlorate', 'radium', 'selenium', 'silver', 'uranium'
        ]

        # Safety thresholds for visual indicators
        self.thresholds = {
            'aluminium': 2.8,
            'ammonia': 32.5,
            'arsenic': 0.01,
            'barium': 2,
            'cadmium': 0.005,
            'chloramine': 4,
            'chromium': 0.1,
            'copper': 1.3,
            'flouride': 1.5,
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

    def load_models(self) -> Dict[str, Any]:
        """
        Load trained models from artifacts directory.
        """
        try:
            models_dir = "artifacts/models"
            if not os.path.exists(models_dir):
                st.error(f"Models directory not found: {models_dir}")
                return {}

            models = {}
            for file_name in os.listdir(models_dir):
                if file_name.endswith('.pkl') and not file_name.endswith('_best.pkl') and file_name != 'scaler.pkl':
                    model_path = os.path.join(models_dir, file_name)
                    model_name = file_name.replace('.pkl', '')

                    try:
                        model = joblib.load(model_path)
                        models[model_name] = model
                        st.success(f"✅ Loaded model: {model_name}")
                    except Exception as e:
                        st.error(f"❌ Failed to load {model_name}: {e}")

            self.models = models
            return models

        except Exception as e:
            st.error(f"Error loading models: {e}")
            return {}

    def load_scaler(self):
        """
        Load the feature scaler (if available).
        """
        try:
            scaler_path = "artifacts/models/scaler.pkl"
            if os.path.exists(scaler_path):
                self.scaler = joblib.load(scaler_path)
                st.info("✅ Loaded feature scaler")
            else:
                st.warning("⚠️ Scaler not found, using raw features")
        except Exception as e:
            st.warning(f"Could not load scaler: {e}")

    def predict_water_quality(self, input_data: Dict[str, float]) -> Dict[str, Any]:
        """
        Make predictions using all loaded models.
        """
        try:
            # Convert input to DataFrame
            input_df = pd.DataFrame([input_data])

            # Create threshold features
            for feature, threshold in self.thresholds.items():
                if feature in input_df.columns:
                    input_df[f"{feature}_high"] = (input_df[feature] > threshold).astype(int)

            # Create interaction features
            if 'nitrates' in input_df.columns and 'nitrites' in input_df.columns:
                input_df['nitrates_nitrites_sum'] = input_df['nitrates'] + input_df['nitrites']
                input_df['nitrates_nitrites_ratio'] = input_df['nitrates'] / (input_df['nitrites'] + 1e-6)

            # Heavy metals interaction
            heavy_metals = ['lead', 'mercury', 'cadmium', 'arsenic']
            available_metals = [metal for metal in heavy_metals if metal in input_df.columns]
            if len(available_metals) > 1:
                input_df['heavy_metals_sum'] = input_df[available_metals].sum(axis=1)
                input_df['heavy_metals_mean'] = input_df[available_metals].mean(axis=1)

            # Scale features if scaler is available
            if self.scaler:
                # The scaler was trained on all features including threshold features
                # We need to scale all features that the scaler expects
                try:
                    input_df_scaled = self.scaler.transform(input_df)
                    input_df = pd.DataFrame(input_df_scaled, columns=input_df.columns)
                    print(f"✅ Features scaled successfully")
                except Exception as e:
                    print(f"⚠️ Scaling failed, using raw features: {e}")

            predictions = {}

            for model_name, model in self.models.items():
                try:
                    # Make prediction
                    prediction = model.predict(input_df)[0]

                    # Get prediction probability if available
                    probability = None
                    if hasattr(model, 'predict_proba'):
                        proba = model.predict_proba(input_df)[0]
                        probability = proba[1] if len(proba) > 1 else proba[0]

                    predictions[model_name] = {
                        'prediction': int(prediction),
                        'probability': float(probability) if probability is not None else None,
                        'confidence': max(probability, 1-probability) if probability is not None else None
                    }

                except Exception as e:
                    st.error(f"Error predicting with {model_name}: {e}")
                    predictions[model_name] = None

            return predictions

        except Exception as e:
            st.error(f"Error in prediction: {e}")
            return {}

    def get_risk_assessment(self, input_data: Dict[str, float]) -> Dict[str, Any]:
        """
        Assess risk based on individual contaminant levels.
        """
        risk_factors = []
        safe_count = 0
        total_contaminants = len(self.thresholds)

        for contaminant, value in input_data.items():
            if contaminant in self.thresholds:
                threshold = self.thresholds[contaminant]
                is_above_threshold = value > threshold

                if is_above_threshold:
                    risk_factors.append({
                        'contaminant': contaminant,
                        'value': value,
                        'threshold': threshold,
                        'risk_level': 'HIGH' if value > threshold * 2 else 'MEDIUM'
                    })
                else:
                    safe_count += 1

        risk_score = len(risk_factors) / total_contaminants if total_contaminants > 0 else 0

        return {
            'risk_factors': risk_factors,
            'safe_contaminants': safe_count,
            'total_contaminants': total_contaminants,
            'risk_score': risk_score,
            'overall_risk': 'HIGH' if risk_score > 0.3 else 'MEDIUM' if risk_score > 0.1 else 'LOW'
        }


def main():
    """
    Main Streamlit application.
    """
    st.set_page_config(
        page_title="Water Quality Predictor",
        page_icon="💧",
        layout="wide",
        initial_sidebar_state="expanded"
    )

    # Initialize predictor
    if 'predictor' not in st.session_state:
        st.session_state.predictor = WaterQualityPredictor()

    predictor = st.session_state.predictor

    # Title and description
    st.title("💧 Water Quality Prediction System")
    st.markdown("""
    **Predict whether water is safe for consumption based on chemical contaminant levels.**

    This AI-powered system analyzes 20 different water quality parameters and provides
    predictions using multiple machine learning models including Random Forest, SVM,
    Logistic Regression, and KNN.
    """)

    # Sidebar for model loading and information
    with st.sidebar:
        st.header("🔧 System Status")

        if st.button("Load Models", type="primary", key="load_models_btn"):
            with st.spinner("Loading trained models..."):
                predictor.models = predictor.load_models()
                predictor.scaler = None
                predictor.load_scaler()
                st.success("✅ Models loaded successfully!")

        if hasattr(predictor, 'models') and predictor.models:
            st.success(f"✅ {len(predictor.models)} models loaded")
            st.markdown("**Available Models:**")
            for model_name in predictor.models.keys():
                display_name = model_name.replace('_model', '').replace('_', ' ').title()
                st.markdown(f"• {display_name}")
        else:
            st.warning("⚠️ Please load models first")

        st.markdown("---")
        st.markdown("### 📊 Safety Thresholds")
        st.markdown("Based on WHO/EPA standards")

    # Main content
    if not hasattr(predictor, 'models') or not predictor.models:
        st.info("👆 Please load the trained models from the sidebar to get started.")
        return

    # Initialize session state for form data
    if 'form_submitted' not in st.session_state:
        st.session_state.form_submitted = False
    if 'input_data' not in st.session_state:
        st.session_state.input_data = {}
    if 'predictions' not in st.session_state:
        st.session_state.predictions = None
    if 'risk_assessment' not in st.session_state:
        st.session_state.risk_assessment = None

    col1, col2 = st.columns([2, 1])

    with col1:
        st.header("🔬 Input Water Quality Parameters")

        # Create input form
        with st.form("water_quality_form", clear_on_submit=False):
            st.markdown("**Enter contaminant levels (mg/L or appropriate units):**")

            # Organize inputs in columns
            cols = st.columns(4)

            input_data = {}

            # Create input fields for each contaminant
            for i, feature in enumerate(predictor.feature_names):
                col_idx = i % 4
                with cols[col_idx]:
                    # Set default values and help text
                    default_val = 0.0
                    help_text = f"Safe limit: {predictor.thresholds[feature]}"

                    input_data[feature] = st.number_input(
                        f"{feature.capitalize()}",
                        min_value=0.0,
                        value=default_val,
                        step=0.001,
                        format="%.4f",
                        help=help_text,
                        key=f"input_{feature}"
                    )

            # Submit button
            submitted = st.form_submit_button("🔍 Analyze Water Quality", type="primary")

            if submitted:
                st.session_state.form_submitted = True
                st.session_state.input_data = input_data.copy()

                # Perform analysis
                with st.spinner("Analyzing water quality..."):
                    st.session_state.risk_assessment = predictor.get_risk_assessment(input_data)
                    st.session_state.predictions = predictor.predict_water_quality(input_data)

                st.success("✅ Analysis completed!")
                st.rerun()

    # Display results if form was submitted
    if st.session_state.form_submitted and st.session_state.input_data:
        st.markdown("---")
        st.header("🎯 Prediction Results")

        # Risk Assessment
        risk_assessment = st.session_state.risk_assessment
        if risk_assessment:
            st.markdown("### 🚨 Risk Assessment")
            risk_col1, risk_col2, risk_col3 = st.columns(3)

            with risk_col1:
                st.metric("Risk Score", ".2%")
            with risk_col2:
                st.metric("Safe Contaminants", risk_assessment['safe_contaminants'])
            with risk_col3:
                st.metric("Total Contaminants", risk_assessment['total_contaminants'])

            if risk_assessment['risk_factors']:
                st.warning(f"⚠️ {len(risk_assessment['risk_factors'])} contaminants above safe limits")
                for factor in risk_assessment['risk_factors']:
                    st.markdown(f"• **{factor['contaminant'].capitalize()}**: {factor['value']:.4f} (limit: {factor['threshold']})")
            else:
                st.success("✅ All parameters within safe limits")

        # Model Predictions
        predictions = st.session_state.predictions
        if predictions:
            st.markdown("### 🤖 Model Predictions")

            # Summary statistics
            safe_predictions = sum(1 for p in predictions.values() if p and p['prediction'] == 1)
            unsafe_predictions = len(predictions) - safe_predictions

            summary_col1, summary_col2, summary_col3 = st.columns(3)

            with summary_col1:
                st.metric("Models Predict Safe", safe_predictions)
            with summary_col2:
                st.metric("Models Predict Unsafe", unsafe_predictions)
            with summary_col3:
                consensus = "SAFE" if safe_predictions > unsafe_predictions else "UNSAFE"
                color = "green" if consensus == "SAFE" else "red"
                st.markdown(f"<h3 style='color: {color};'>Consensus: {consensus}</h3>", unsafe_allow_html=True)

            # Individual model predictions
            for model_name, result in predictions.items():
                if result:
                    pred_text = "SAFE ✅" if result['prediction'] == 1 else "UNSAFE ❌"
                    color = "green" if result['prediction'] == 1 else "red"

                    model_col1, model_col2, model_col3 = st.columns([2, 1, 1])

                    with model_col1:
                        display_name = model_name.replace('_model', '').replace('_', ' ').title()
                        st.markdown(f"**{display_name}**")
                    with model_col2:
                        st.markdown(f"<span style='color: {color}; font-weight: bold;'>{pred_text}</span>", unsafe_allow_html=True)
                    with model_col3:
                        if result['confidence']:
                            st.metric("Confidence", ".1%")

                    # Show probability if available
                    if result['probability'] is not None:
                        prob_safe = result['probability'] if result['prediction'] == 1 else (1 - result['probability'])
                        st.progress(prob_safe)
                        st.caption(".1%")
                    else:
                        # Fallback for models without probability estimation
                        confidence_level = "High" if result['confidence'] and result['confidence'] > 0.8 else "Medium" if result['confidence'] and result['confidence'] > 0.6 else "Low"
                        st.caption(f"Confidence: {confidence_level}")

            # Recommendations
            st.markdown("### 💡 Recommendations")

            if consensus == "SAFE":
                st.success("""
                ✅ **Water appears to be safe for consumption**

                • All quality parameters are within acceptable limits
                • Regular monitoring recommended
                • Consider installing water filtration for additional safety
                """)
            else:
                st.error("""
                ❌ **Water may not be safe for consumption**

                • One or more contaminants exceed safe limits
                • Consult local water authority
                • Consider water treatment or alternative sources
                • Professional testing recommended
                """)

            # Show input summary
            with st.expander("📊 Input Summary"):
                input_df = pd.DataFrame([st.session_state.input_data])
                st.dataframe(input_df.T, use_container_width=True)

        else:
            st.error("❌ Prediction failed. Please check your inputs and try again.")

    with col2:
        st.header("📋 Quick Reference")
        st.markdown("""
        **Safe Drinking Water Limits:**
        - Aluminium: < 2.8 mg/L
        - Arsenic: < 0.01 mg/L
        - Lead: < 0.015 mg/L
        - Mercury: < 0.002 mg/L
        - Bacteria/Viruses: 0 (none)
        - And more...
        """)

        # Add some helpful information
        st.markdown("### 💡 Tips")
        st.markdown("""
        • Enter values in mg/L (milligrams per liter)
        • Use decimal values for precision
        • Click 'Analyze' to get predictions
        • All 4 ML models will provide predictions
        """)

    # Footer
    st.markdown("---")
    st.markdown("""
    **Built with:** Streamlit, scikit-learn, pandas, numpy
    **Models:** Random Forest, SVM, Logistic Regression, KNN
    **Data Source:** Water Quality Dataset with 20 contaminants
    """)


if __name__ == "__main__":
    main()
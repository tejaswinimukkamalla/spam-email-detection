import streamlit as st
import joblib
import numpy as np
import os

# --------------------------------------------------
# Page Configuration
# --------------------------------------------------
st.set_page_config(
    page_title="Spam Email Detection",
    page_icon="📧",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --------------------------------------------------
# Custom CSS for Better Styling
# --------------------------------------------------
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        color: #1f2937;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #6b7280;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: #f9fafb;
        border: 1px solid #e5e7eb;
        border-radius: 12px;
        padding: 1.25rem;
        margin-bottom: 1rem;
    }
    .metric-label {
        font-size: 0.875rem;
        font-weight: 600;
        color: #6b7280;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .metric-value {
        font-size: 2rem;
        font-weight: 700;
        margin-top: 0.25rem;
    }
    .result-spam {
        color: #dc2626;
    }
    .result-ham {
        color: #16a34a;
    }
    .probability-bar {
        height: 8px;
        border-radius: 4px;
        background: #e5e7eb;
        overflow: hidden;
        margin-top: 0.5rem;
    }
    .probability-fill {
        height: 100%;
        border-radius: 4px;
        transition: width 0.3s ease;
    }
    .stTextArea textarea {
        font-family: 'Monospace', monospace;
        font-size: 0.9rem;
    }
    .model-badge {
        display: inline-block;
        padding: 0.25rem 0.75rem;
        border-radius: 9999px;
        font-size: 0.75rem;
        font-weight: 600;
        margin-right: 0.5rem;
        margin-bottom: 0.5rem;
    }
    .badge-svm { background: #dbeafe; color: #1d4ed8; }
    .badge-xgb { background: #dcfce7; color: #166534; }
    .badge-hybrid { background: #f3e8ff; color: #7c3aed; }
    .footer {
        margin-top: 3rem;
        padding-top: 1.5rem;
        border-top: 1px solid #e5e7eb;
        color: #9ca3af;
        font-size: 0.875rem;
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# Model Loading (Cached)
# --------------------------------------------------
@st.cache_resource
def load_models():
    """Load all trained models and vectorizer."""
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    models_dir = os.path.join(base_dir, "models")

    try:
        vectorizer = joblib.load(os.path.join(models_dir, "tfidf_vectorizer.joblib"))
        svm_model = joblib.load(os.path.join(models_dir, "final_svm_model.joblib"))
        xgb_model = joblib.load(os.path.join(models_dir, "final_xgboost_model.joblib"))
        meta_model = joblib.load(os.path.join(models_dir, "hybrid_meta_classifier.joblib"))

        return vectorizer, svm_model, xgb_model, meta_model, True
    except Exception as e:
        return None, None, None, None, str(e)

# --------------------------------------------------
# Prediction Function
# --------------------------------------------------
def predict_email(text, vectorizer, svm_model, xgb_model, meta_model):
    """Get predictions from all three models."""
    # Transform text using TF-IDF vectorizer
    X_tfidf = vectorizer.transform([text])

    # Get probability scores from base models
    svm_prob = svm_model.predict_proba(X_tfidf)[:, 1][0]
    xgb_prob = xgb_model.predict_proba(X_tfidf)[:, 1][0]

    # Stacking: use meta-classifier on base model probabilities
    meta_features = np.column_stack([[svm_prob], [xgb_prob]])
    hybrid_prob = meta_model.predict_proba(meta_features)[:, 1][0]

    # Convert to binary predictions (threshold = 0.5)
    svm_pred = int(svm_prob >= 0.5)
    xgb_pred = int(xgb_prob >= 0.5)
    hybrid_pred = int(hybrid_prob >= 0.5)

    return {
        "svm": {"prediction": svm_pred, "probability": svm_prob},
        "xgboost": {"prediction": xgb_pred, "probability": xgb_prob},
        "hybrid": {"prediction": hybrid_pred, "probability": hybrid_prob}
    }

# --------------------------------------------------
# Main App
# --------------------------------------------------
def main():
    # Load models
    vectorizer, svm_model, xgb_model, meta_model, load_success = load_models()

    # Header
    st.markdown('<h1 class="main-header">📧 Spam Email Detection</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Paste an email below to classify it as Spam or Normal (Ham) using our hybrid ML pipeline.</p>', unsafe_allow_html=True)

    # Model Status in Sidebar
    with st.sidebar:
        st.markdown("### 🔧 Model Status")
        if load_success is True:
            st.success("✅ All models loaded successfully")

            st.markdown("### 📊 Model Performance (Test Set)")
            st.markdown("""
            | Model | Accuracy | Precision | Recall | F1-Score |
            |-------|----------|-----------|--------|----------|
            | SVM | 99.0% | 100% | 98.2% | 99.1% |
            | XGBoost | 95.0% | 91.8% | 100% | 95.7% |
            | **Hybrid (Stacking)** | **99.0%** | **100%** | **98.2%** | **99.1%** |
            """)

            st.markdown("### ℹ️ How It Works")
            st.markdown("""
            1. **TF-IDF Vectorization** — Email text → 10,000 features (unigrams + bigrams)
            2. **Base Models** — SVM (linear) & XGBoost predict spam probability
            3. **Stacking Ensemble** — Logistic Regression combines both probabilities for final decision
            """)
        else:
            st.error(f"❌ Failed to load models: {load_success}")
            st.stop()

        st.markdown("---")
        st.markdown("**Dataset:** Enron Spam/Ham (500 emails)")
        st.markdown("**Features:** TF-IDF (1-2 grams, 10K max)")

    # Input Area
    st.markdown("### ✍️ Enter Email Text")

    col1, col2 = st.columns([3, 1])
    with col1:
        email_text = st.text_area(
            "",
            height=200,
            placeholder="Paste the full email content here (subject, body, headers, etc.)...",
            label_visibility="collapsed"
        )

    with col2:
        st.markdown("<br>", unsafe_allow_html=True)
        detect_btn = st.button("🔍 Detect Spam", type="primary", use_container_width=True)
        clear_btn = st.button("🗑️ Clear", use_container_width=True)

    if clear_btn:
        st.rerun()

    # Process on button click
    if detect_btn:
        if not email_text or not email_text.strip():
            st.warning("⚠️ Please enter some email text to analyze.")
        else:
            with st.spinner("Analyzing email..."):
                results = predict_email(email_text.strip(), vectorizer, svm_model, xgb_model, meta_model)

            # Display Results
            st.markdown("### 📋 Detection Results")

            # Overall verdict (using hybrid model)
            hybrid_result = results["hybrid"]
            is_spam = hybrid_result["prediction"] == 1
            confidence = hybrid_result["probability"]

            verdict_col1, verdict_col2 = st.columns([2, 1])
            with verdict_col1:
                if is_spam:
                    st.markdown(f"""
                    <div class="metric-card" style="border-left: 4px solid #dc2626;">
                        <div class="metric-label">Final Verdict</div>
                        <div class="metric-value result-spam">🚫 SPAM</div>
                        <div style="margin-top: 0.5rem; color: #6b7280;">
                            Hybrid model confidence: <strong>{confidence:.1%}</strong>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown(f"""
                    <div class="metric-card" style="border-left: 4px solid #16a34a;">
                        <div class="metric-label">Final Verdict</div>
                        <div class="metric-value result-ham">✅ NORMAL (HAM)</div>
                        <div style="margin-top: 0.5rem; color: #6b7280;">
                            Hybrid model confidence: <strong>{confidence:.1%}</strong>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

            with verdict_col2:
                # Confidence gauge
                st.markdown("**Confidence Level**")
                if confidence >= 0.9:
                    conf_color = "#16a34a"
                    conf_label = "Very High"
                elif confidence >= 0.7:
                    conf_color = "#f59e0b"
                    conf_label = "High"
                elif confidence >= 0.5:
                    conf_color = "#f97316"
                    conf_label = "Moderate"
                else:
                    conf_color = "#dc2626"
                    conf_label = "Low"

                st.markdown(f"""
                <div class="probability-bar">
                    <div class="probability-fill" style="width: {confidence*100}%; background: {conf_color};"></div>
                </div>
                <div style="display: flex; justify-content: space-between; margin-top: 0.25rem; font-size: 0.75rem; color: #6b7280;">
                    <span>0%</span>
                    <span>{conf_label} ({confidence:.0%})</span>
                    <span>100%</span>
                </div>
                """, unsafe_allow_html=True)

            # Individual Model Results
            st.markdown("### 🔬 Individual Model Predictions")

            model_cols = st.columns(3)

            model_info = [
                ("SVM", results["svm"], "badge-svm"),
                ("XGBoost", results["xgboost"], "badge-xgb"),
                ("Stacking Hybrid", results["hybrid"], "badge-hybrid")
            ]

            for idx, (name, result, badge_class) in enumerate(model_info):
                with model_cols[idx]:
                    pred = result["prediction"]
                    prob = result["probability"]
                    label = "SPAM" if pred == 1 else "NORMAL"
                    label_class = "result-spam" if pred == 1 else "result-ham"

                    st.markdown(f"""
                    <div class="metric-card">
                        <span class="model-badge {badge_class}">{name}</span>
                        <div class="metric-label">Prediction</div>
                        <div class="metric-value {label_class}">{label}</div>
                        <div class="metric-label">Spam Probability</div>
                        <div class="metric-value">{prob:.1%}</div>
                        <div class="probability-bar">
                            <div class="probability-fill" style="width: {prob*100}%; background: {'#dc2626' if pred == 1 else '#16a34a'};"></div>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

            # Interpretation Guide
            with st.expander("📖 How to Interpret Results"):
                st.markdown("""
                **Spam Probability** — The model's confidence that the email is spam (0% = definitely normal, 100% = definitely spam).

                **Threshold** — At 50% probability, the model classifies as spam. Probabilities near 50% indicate uncertainty.

                **Model Agreement** — When all three models agree, confidence is highest. Disagreement suggests the email has ambiguous characteristics.

                **Hybrid Model** — The stacking ensemble (Logistic Regression on SVM + XGBoost probabilities) typically provides the most robust prediction by combining the strengths of both base models.

                **Note** — This model was trained on the Enron spam/ham dataset (500 emails). Performance on modern spam/phishing emails may vary.
                """)

    # Footer
    st.markdown("""
    <div class="footer">
        <strong>Spam Email Detection System</strong> — Final Year Project<br>
        Hybrid ML Pipeline: TF-IDF → SVM + XGBoost → Stacking Ensemble<br>
        Built with Streamlit, scikit-learn, XGBoost
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
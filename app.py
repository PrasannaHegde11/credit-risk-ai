"""
app.py - Streamlit UI for Credit Risk Assessment
Enhanced with configurable parameters, custom CSV upload, and model retraining
"""

import streamlit as st
import pandas as pd
import numpy as np
from tools import (
    run_full_pipeline,
    train_model_on_custom_data,
    load_and_prepare_data,
    validate_uploaded_csv,
    get_model_info
)
import os
from datetime import datetime

st.set_page_config(
    page_title="Credit Risk Assessment",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded"
)

if 'analysis_history' not in st.session_state:
    st.session_state.analysis_history = []

if 'current_data' not in st.session_state:
    st.session_state.current_data = None

if 'model_retrained' not in st.session_state:
    st.session_state.model_retrained = False


def generate_sample_data(n_samples=100):
    np.random.seed(42)
    data = {
        'ID': range(1, n_samples + 1),
        'LIMIT_BAL': np.random.randint(10000, 500000, n_samples),
        'SEX': np.random.choice([1, 2], n_samples),
        'EDUCATION': np.random.choice([1, 2, 3, 4], n_samples),
        'MARRIAGE': np.random.choice([1, 2, 3], n_samples),
        'AGE': np.random.randint(21, 70, n_samples),
    }
    data['PAY_0'] = np.random.choice([-1, 0, 1, 2], n_samples)
    for i in range(2, 7):
        data[f'PAY_{i}'] = np.random.choice([-1, 0, 1, 2], n_samples)
    for i in range(1, 7):
        data[f'BILL_AMT{i}'] = np.random.randint(0, 300000, n_samples)
    for i in range(1, 7):
        data[f'PAY_AMT{i}'] = np.random.randint(0, 100000, n_samples)
    data['default.payment.next.month'] = np.random.choice([0, 1], n_samples, p=[0.78, 0.22])
    df = pd.DataFrame(data)
    return df


def save_analysis_to_history(report, params):
    st.session_state.analysis_history.append({
        'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        'report': report,
        'params': params
    })
    if len(st.session_state.analysis_history) > 10:
        st.session_state.analysis_history = st.session_state.analysis_history[-10:]


st.title("💳 Credit Risk Assessment System")
st.markdown("**AI-powered default risk prediction with configurable thresholds**")
st.markdown("---")

st.sidebar.header("⚙️ Configuration")

st.sidebar.subheader("1️⃣ Data Source")
data_source = st.sidebar.radio(
    "Choose data source:",
    ["Auto-Generate Sample Data", "Upload Custom CSV", "Use Default UCI Dataset"]
)

custom_data = None
data_info = ""

if data_source == "Auto-Generate Sample Data":
    n_samples = st.sidebar.slider("Sample Data Size", 50, 500, 100, 50)
    if st.sidebar.button("🔄 Generate New Sample"):
        with st.spinner("Generating sample data..."):
            custom_data = generate_sample_data(n_samples)
            st.session_state.current_data = custom_data
            st.sidebar.success(f"✅ Generated {n_samples} sample customers with UCI format")
    if st.session_state.current_data is not None:
        custom_data = st.session_state.current_data
        data_info = f"Using generated data: {len(custom_data)} records, {len(custom_data.columns)} columns"
    else:
        custom_data = generate_sample_data(n_samples)
        st.session_state.current_data = custom_data
        data_info = f"Using generated data: {len(custom_data)} records, {len(custom_data.columns)} columns"

elif data_source == "Upload Custom CSV":
    uploaded_file = st.sidebar.file_uploader("Choose CSV file", type=['csv'])
    if uploaded_file is not None:
        try:
            custom_data = pd.read_csv(uploaded_file)
            st.session_state.current_data = custom_data
            is_valid, message = validate_uploaded_csv(custom_data)
            if is_valid:
                st.sidebar.success(f"✅ Loaded: {uploaded_file.name}")
                st.sidebar.info(f"{len(custom_data)} records, {len(custom_data.columns)} columns")
            else:
                st.sidebar.warning("⚠️ CSV Issues Detected:")
                st.sidebar.text(message)
                st.sidebar.info("The system will attempt to auto-fix these issues during processing.")
            data_info = f"Uploaded: {uploaded_file.name} ({len(custom_data)} records)"
            with st.sidebar.expander("📄 Preview Data"):
                st.dataframe(custom_data.head(3))
        except Exception as e:
            st.sidebar.error(f"❌ Error reading file: {str(e)}")
            custom_data = None
    else:
        st.sidebar.info("👆 Upload a CSV file to begin")

else:
    if os.path.exists('UCI_Credit_Card.csv'):
        data_info = "Using default UCI Credit Card dataset"
        st.sidebar.success("✅ Default dataset available")
    else:
        st.sidebar.error("❌ Default dataset not found: UCI_Credit_Card.csv")
        data_info = "Default dataset not available"

st.sidebar.subheader("2️⃣ Model Training")
retrain_model = st.sidebar.checkbox(
    "Retrain Model on " + ("Uploaded" if data_source == "Upload Custom CSV" else "Generated") + " Data",
    value=(data_source != "Use Default UCI Dataset"),
)

st.sidebar.subheader("3️⃣ Risk Thresholds")
high_threshold = st.sidebar.slider(
    "HIGH Risk Threshold (%)", 30, 70, 40, 5
) / 100

medium_threshold = st.sidebar.slider(
    "MEDIUM Risk Threshold (%)", 10, 40, 20, 5
) / 100

st.sidebar.subheader("4️⃣ Analysis Settings")
top_n = st.sidebar.slider(
    "Top-Risk Customers to Show", 5, 50, 10, 5
)

st.sidebar.markdown("---")
st.sidebar.subheader("📊 Model Status")
model_info = get_model_info()
if model_info['exists']:
    st.sidebar.success(f"✅ Model: {model_info['type']}")
else:
    st.sidebar.warning("⚠️ No trained model found")

st.sidebar.markdown("---")
run_button = st.sidebar.button("🚀 Run Analysis", type="primary", use_container_width=True)

if run_button:
    if custom_data is None and data_source != "Use Default UCI Dataset":
        st.error("❌ No data available. Please upload a CSV or generate sample data.")
        st.stop()

    progress_bar = st.progress(0)
    status_text = st.empty()

    try:
        status_text.text("📊 Loading data...")
        progress_bar.progress(10)

        if custom_data is not None:
            st.info(f"📁 {data_info}")

        if retrain_model and custom_data is not None:
            status_text.text("🤖 Retraining model on data...")
            progress_bar.progress(30)
            try:
                model, train_acc, test_acc = train_model_on_custom_data(custom_data)
                st.session_state.model_retrained = True
                st.success(f"✅ Model retrained! Test Accuracy: {test_acc:.1%}")
                progress_bar.progress(50)
            except Exception as e:
                st.error(f"❌ Model training failed: {str(e)}")
                st.stop()
        else:
            progress_bar.progress(50)

        status_text.text("🔍 Running risk assessment...")
        progress_bar.progress(70)

        report = run_full_pipeline(
            top_n=top_n,
            high_threshold=high_threshold,
            medium_threshold=medium_threshold,
            custom_data=custom_data
        )

        progress_bar.progress(90)
        save_analysis_to_history(report, {
            'data_source': data_source,
            'high_threshold': high_threshold,
            'medium_threshold': medium_threshold,
            'top_n': top_n,
            'retrained': retrain_model
        })

        progress_bar.progress(100)
        status_text.text("✅ Analysis complete!")

        st.success("🎉 Analysis completed successfully!")
        st.balloons()

        tab1, tab2, tab3, tab4, tab5 = st.tabs([
            "📋 Executive Summary",
            "📊 Risk Metrics",
            "🎯 Top Customers",
            "📜 History",
            "🔍 Raw Output"
        ])

        with tab1:
            st.subheader("Executive Summary")
            lines = report.split('\n')
            total_customers = 0
            avg_risk = 0.0
            high_count = medium_count = low_count = 0
            for line in lines:
                if 'Total customers scored:' in line:
                    total_customers = int(line.split(':')[1].strip())
                elif 'Average predicted default probability:' in line:
                    avg_risk = float(line.split(':')[1].strip())
                elif '- HIGH:' in line:
                    high_count = int(line.split(':')[1].split()[0])
                elif '- MEDIUM:' in line:
                    medium_count = int(line.split(':')[1].split()[0])
                elif '- LOW:' in line:
                    low_count = int(line.split(':')[1].split()[0])

            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Total Customers", f"{total_customers:,}")
            with col2:
                st.metric("Avg Default Risk", f"{avg_risk:.1%}")
            with col3:
                st.metric("HIGH Risk", high_count)
            with col4:
                st.metric("MEDIUM Risk", medium_count)

            st.markdown("### Risk Distribution")
            risk_data = pd.DataFrame({
                'Risk Category': ['HIGH', 'MEDIUM', 'LOW'],
                'Count': [high_count, medium_count, low_count]
            })
            st.bar_chart(risk_data.set_index('Risk Category'))

        with tab2:
            st.subheader("Detailed Risk Metrics")
            st.markdown(f"""
            **Thresholds Applied:**
            - 🔴 **HIGH Risk**: ≥ {high_threshold:.0%}
            - 🟡 **MEDIUM Risk**: ≥ {medium_threshold:.0%}
            - 🟢 **LOW Risk**: < {medium_threshold:.0%}
            """)
            risk_breakdown = pd.DataFrame({
                'Risk Level': ['HIGH', 'MEDIUM', 'LOW'],
                'Count': [high_count, medium_count, low_count]
            })
            st.dataframe(risk_breakdown, use_container_width=True, hide_index=True)

        with tab3:
            st.subheader(f"Top {top_n} Highest-Risk Customers")
            lines = report.split('\n')
            in_table = False
            table_lines = []
            for line in lines:
                if f'Top {top_n} highest-risk customers:' in line:
                    in_table = True
                    continue
                if in_table:
                    if line.strip() == '' or 'Summary interpretation:' in line:
                        break
                    table_lines.append(line)
            if table_lines:
                st.code('\n'.join(table_lines), language=None)

        with tab4:
            st.subheader("Analysis History")
            if st.session_state.analysis_history:
                for i, entry in enumerate(reversed(st.session_state.analysis_history)):
                    with st.expander(f"Run #{len(st.session_state.analysis_history)-i} - {entry['timestamp']}"):
                        st.markdown(f"**Parameters:** {entry['params']}")
                        st.code(entry['report'], language=None)
            else:
                st.info("No analysis history yet. Run an analysis to see results here.")

        with tab5:
            st.subheader("Raw Output")
            st.code(report, language=None)
            st.download_button(
                label="📥 Download Full Report",
                data=report,
                file_name=f"credit_risk_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                mime="text/plain"
            )

    except Exception as e:
        progress_bar.progress(0)
        status_text.text("")
        st.error(f"❌ Error during analysis: {str(e)}")
else:
    st.info("👈 Configure settings in the sidebar and click **'Run Analysis'** to begin")
    with st.expander("📋 Show Sample Data Format"):
        sample = generate_sample_data(5)
        st.dataframe(sample.head())

st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: #888;'>"
    "Credit Risk Assessment System | Built with Streamlit & scikit-learn"
    "</div>",
    unsafe_allow_html=True
)

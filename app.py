"""
Professional Data Science Workbench
A comprehensive Streamlit application for everyday data-science tasks.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    mean_squared_error, r2_score, mean_absolute_error
)
from scipy import stats
import io
import warnings

warnings.filterwarnings("ignore")

# -----------------------------------------------------------------------------
# Page Configuration
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Data Science Workbench",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for a clean, professional look
st.markdown("""
<style>
    /* Main header */
    .main-header {
        font-size: 2.4rem;
        font-weight: 700;
        color: #1E3A5F;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.05rem;
        color: #5A6A7A;
        margin-bottom: 1.5rem;
    }
    /* Metric cards */
    div[data-testid="stMetric"] {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 12px 16px;
    }
    /* Section headers */
    .section-title {
        font-size: 1.35rem;
        font-weight: 600;
        color: #1E3A5F;
        border-bottom: 2px solid #3B82F6;
        padding-bottom: 0.3rem;
        margin-top: 1.2rem;
        margin-bottom: 1rem;
    }
    /* Sidebar */
    section[data-testid="stSidebar"] {
        background-color: #F1F5F9;
    }
    /* Buttons */
    .stButton > button {
        border-radius: 8px;
        font-weight: 500;
    }
    /* Dataframe */
    .stDataFrame {
        border-radius: 8px;
    }
</style>
""", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# Helper Functions
# -----------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_data(uploaded_file):
    """Load CSV or Excel file into a DataFrame."""
    try:
        if uploaded_file.name.endswith(".csv"):
            df = pd.read_csv(uploaded_file)
        elif uploaded_file.name.endswith((".xlsx", ".xls")):
            df = pd.read_excel(uploaded_file)
        else:
            st.error("Unsupported file format. Please upload CSV or Excel.")
            return None
        return df
    except Exception as e:
        st.error(f"Error loading file: {e}")
        return None


def get_numeric_columns(df: pd.DataFrame) -> list:
    return df.select_dtypes(include=[np.number]).columns.tolist()


def get_categorical_columns(df: pd.DataFrame) -> list:
    return df.select_dtypes(include=["object", "category", "bool"]).columns.tolist()


def dataframe_info(df: pd.DataFrame) -> pd.DataFrame:
    """Create a rich info table similar to df.info() + extra stats."""
    info = pd.DataFrame({
        "Column": df.columns,
        "Data Type": df.dtypes.astype(str),
        "Non-Null Count": df.count().values,
        "Null Count": df.isnull().sum().values,
        "Null %": (df.isnull().sum() / len(df) * 100).round(2).values,
        "Unique Values": df.nunique().values,
        "Memory (KB)": (df.memory_usage(deep=True)[1:] / 1024).round(2).values,
    })
    return info


# -----------------------------------------------------------------------------
# Sidebar
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 📊 Data Science Workbench")
    st.markdown("---")
    st.markdown("### 📁 Data Upload")

    uploaded_file = st.file_uploader(
        "Upload your dataset",
        type=["csv", "xlsx", "xls"],
        help="Supported formats: CSV, Excel (.xlsx, .xls)"
    )

    st.markdown("---")
    st.markdown("### 🧭 Navigation")
    page = st.radio(
        "Go to",
        [
            "🏠 Overview",
            "🔍 Exploratory Analysis",
            "📈 Visualizations",
            "🧹 Data Cleaning",
            "🤖 Modeling",
            "📥 Export"
        ],
        label_visibility="collapsed"
    )

    st.markdown("---")
    st.markdown(
        "<div style='font-size:0.8rem; color:#64748B;'>"
        "Built for professional data science workflows<br>"
        "Upload → Explore → Clean → Model → Export"
        "</div>",
        unsafe_allow_html=True
    )

# -----------------------------------------------------------------------------
# Main Content
# -----------------------------------------------------------------------------
st.markdown('<p class="main-header">📊 Data Science Workbench</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="sub-header">A professional environment for exploration, cleaning, visualization and modeling</p>',
    unsafe_allow_html=True
)

if uploaded_file is None:
    st.info("👆 Please upload a CSV or Excel file using the sidebar to get started.")
    st.markdown("""
    ### What you can do with this app
    | Section | Capabilities |
    |---------|--------------|
    | **Overview** | Shape, dtypes, missing values, descriptive statistics, sample data |
    | **Exploratory Analysis** | Correlations, distributions, outlier detection, target analysis |
    | **Visualizations** | Interactive histograms, scatter, box, heatmap, pair plots |
    | **Data Cleaning** | Handle missing values, drop columns, encode categoricals, scale features |
    | **Modeling** | Quick baseline models (classification / regression) with metrics |
    | **Export** | Download cleaned data or reports |
    """)
    st.stop()

# Load data
df = load_data(uploaded_file)
if df is None:
    st.stop()

# Keep a working copy in session state
if "df_original" not in st.session_state or st.session_state.get("file_name") != uploaded_file.name:
    st.session_state.df_original = df.copy()
    st.session_state.df_clean = df.copy()
    st.session_state.file_name = uploaded_file.name

df_work = st.session_state.df_clean

# =============================================================================
# PAGE: OVERVIEW
# =============================================================================
if page == "🏠 Overview":
    st.markdown('<p class="section-title">Dataset Overview</p>', unsafe_allow_html=True)

    # KPI metrics
    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Rows", f"{df_work.shape[0]:,}")
    col2.metric("Columns", f"{df_work.shape[1]:,}")
    col3.metric("Numeric Cols", len(get_numeric_columns(df_work)))
    col4.metric("Categorical Cols", len(get_categorical_columns(df_work)))
    col5.metric("Missing Cells", f"{df_work.isnull().sum().sum():,}")

    st.markdown("---")

    tab1, tab2, tab3, tab4 = st.tabs(["📋 Sample Data", "ℹ️ Column Info", "📊 Descriptive Stats", "🔍 Missing Values"])

    with tab1:
        st.subheader("First 50 rows")
        st.dataframe(df_work.head(50), use_container_width=True, height=400)
        st.subheader("Last 10 rows")
        st.dataframe(df_work.tail(10), use_container_width=True)

    with tab2:
        st.subheader("Column Information")
        info_df = dataframe_info(df_work)
        st.dataframe(info_df, use_container_width=True, hide_index=True)

    with tab3:
        st.subheader("Descriptive Statistics (Numeric)")
        if get_numeric_columns(df_work):
            st.dataframe(df_work.describe().T.style.format("{:.3f}"), use_container_width=True)
        else:
            st.warning("No numeric columns found.")

        st.subheader("Descriptive Statistics (Categorical)")
        cat_cols = get_categorical_columns(df_work)
        if cat_cols:
            st.dataframe(df_work[cat_cols].describe().T, use_container_width=True)
        else:
            st.info("No categorical columns found.")

    with tab4:
        st.subheader("Missing Value Analysis")
        missing = df_work.isnull().sum()
        missing = missing[missing > 0].sort_values(ascending=False)

        if missing.empty:
            st.success("✅ No missing values detected in the dataset.")
        else:
            missing_df = pd.DataFrame({
                "Column": missing.index,
                "Missing Count": missing.values,
                "Missing %": (missing.values / len(df_work) * 100).round(2)
            })
            st.dataframe(missing_df, use_container_width=True, hide_index=True)

            fig = px.bar(
                missing_df,
                x="Column",
                y="Missing %",
                title="Missing Values by Column (%)",
                color="Missing %",
                color_continuous_scale="Reds"
            )
            fig.update_layout(xaxis_tickangle=-45, height=400)
            st.plotly_chart(fig, use_container_width=True)

# =============================================================================
# PAGE: EXPLORATORY ANALYSIS
# =============================================================================
elif page == "🔍 Exploratory Analysis":
    st.markdown('<p class="section-title">Exploratory Data Analysis</p>', unsafe_allow_html=True)

    numeric_cols = get_numeric_columns(df_work)
    cat_cols = get_categorical_columns(df_work)

    tab1, tab2, tab3, tab4 = st.tabs([
        "🔗 Correlation",
        "📦 Distributions",
        "🎯 Target Analysis",
        "⚠️ Outlier Detection"
    ])

    with tab1:
        st.subheader("Correlation Matrix")
        if len(numeric_cols) < 2:
            st.warning("Need at least 2 numeric columns for correlation analysis.")
        else:
            corr_method = st.selectbox("Correlation method", ["pearson", "spearman", "kendall"])
            corr = df_work[numeric_cols].corr(method=corr_method)

            fig = px.imshow(
                corr,
                text_auto=".2f",
                aspect="auto",
                color_continuous_scale="RdBu_r",
                title=f"{corr_method.capitalize()} Correlation Heatmap"
            )
            fig.update_layout(height=600)
            st.plotly_chart(fig, use_container_width=True)

            st.subheader("Strongest Correlations")
            # Upper triangle
            mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
            corr_pairs = corr.where(mask).stack().reset_index()
            corr_pairs.columns = ["Feature 1", "Feature 2", "Correlation"]
            corr_pairs["Abs Corr"] = corr_pairs["Correlation"].abs()
            corr_pairs = corr_pairs.sort_values("Abs Corr", ascending=False).head(15)
            st.dataframe(corr_pairs.drop(columns="Abs Corr"), use_container_width=True, hide_index=True)

    with tab2:
        st.subheader("Univariate Distributions")
        if not numeric_cols:
            st.warning("No numeric columns available.")
        else:
            selected_col = st.selectbox("Select numeric column", numeric_cols, key="dist_col")
            col_a, col_b = st.columns(2)

            with col_a:
                fig = px.histogram(
                    df_work, x=selected_col, nbins=40,
                    title=f"Histogram – {selected_col}",
                    marginal="box"
                )
                st.plotly_chart(fig, use_container_width=True)

            with col_b:
                fig = px.box(df_work, y=selected_col, title=f"Box Plot – {selected_col}")
                st.plotly_chart(fig, use_container_width=True)

            # Skewness & Kurtosis
            series = df_work[selected_col].dropna()
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Mean", f"{series.mean():.3f}")
            c2.metric("Median", f"{series.median():.3f}")
            c3.metric("Skewness", f"{series.skew():.3f}")
            c4.metric("Kurtosis", f"{series.kurtosis():.3f}")

    with tab3:
        st.subheader("Target Variable Analysis")
        all_cols = df_work.columns.tolist()
        target = st.selectbox("Select target column", all_cols)

        if target in numeric_cols:
            st.write("**Numeric Target – Distribution & Relationships**")
            fig = px.histogram(df_work, x=target, nbins=40, title=f"Target Distribution: {target}")
            st.plotly_chart(fig, use_container_width=True)

            # Top correlated features
            if len(numeric_cols) > 1:
                corrs = df_work[numeric_cols].corr()[target].drop(target).abs().sort_values(ascending=False).head(10)
                fig = px.bar(
                    x=corrs.values, y=corrs.index, orientation="h",
                    title=f"Top Features Correlated with {target}",
                    labels={"x": "Absolute Correlation", "y": "Feature"}
                )
                st.plotly_chart(fig, use_container_width=True)
        else:
            st.write("**Categorical Target – Class Distribution**")
            counts = df_work[target].value_counts().reset_index()
            counts.columns = [target, "Count"]
            fig = px.bar(counts, x=target, y="Count", title=f"Class Distribution – {target}", color="Count")
            st.plotly_chart(fig, use_container_width=True)
            st.dataframe(counts, use_container_width=True, hide_index=True)

    with tab4:
        st.subheader("Outlier Detection (IQR Method)")
        if not numeric_cols:
            st.warning("No numeric columns available.")
        else:
            col_out = st.selectbox("Select column for outlier analysis", numeric_cols, key="out_col")
            series = df_work[col_out].dropna()
            Q1 = series.quantile(0.25)
            Q3 = series.quantile(0.75)
            IQR = Q3 - Q1
            lower = Q1 - 1.5 * IQR
            upper = Q3 + 1.5 * IQR
            outliers = series[(series < lower) | (series > upper)]

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Lower Bound", f"{lower:.3f}")
            c2.metric("Upper Bound", f"{upper:.3f}")
            c3.metric("Outliers Count", len(outliers))
            c4.metric("Outliers %", f"{len(outliers)/len(series)*100:.2f}%")

            fig = px.box(df_work, y=col_out, title=f"Box Plot with Outliers – {col_out}")
            st.plotly_chart(fig, use_container_width=True)

            if not outliers.empty:
                st.write("Outlier values (first 50):")
                st.write(outliers.head(50).tolist())

# =============================================================================
# PAGE: VISUALIZATIONS
# =============================================================================
elif page == "📈 Visualizations":
    st.markdown('<p class="section-title">Interactive Visualizations</p>', unsafe_allow_html=True)

    numeric_cols = get_numeric_columns(df_work)
    cat_cols = get_categorical_columns(df_work)
    all_cols = df_work.columns.tolist()

    viz_type = st.selectbox(
        "Choose visualization type",
        [
            "Histogram",
            "Scatter Plot",
            "Box Plot",
            "Violin Plot",
            "Bar Chart (Categorical)",
            "Correlation Heatmap",
            "Pair Plot (Sampled)",
            "Line Chart"
        ]
    )

    st.markdown("---")

    if viz_type == "Histogram":
        col = st.selectbox("Column", numeric_cols)
        color = st.selectbox("Color by (optional)", [None] + cat_cols)
        bins = st.slider("Number of bins", 10, 100, 40)
        fig = px.histogram(df_work, x=col, color=color, nbins=bins, marginal="rug",
                           title=f"Histogram of {col}")
        st.plotly_chart(fig, use_container_width=True)

    elif viz_type == "Scatter Plot":
        c1, c2 = st.columns(2)
        x_col = c1.selectbox("X-axis", numeric_cols, key="sc_x")
        y_col = c2.selectbox("Y-axis", numeric_cols, key="sc_y")
        color = st.selectbox("Color by", [None] + all_cols)
        size = st.selectbox("Size by", [None] + numeric_cols)
        fig = px.scatter(df_work, x=x_col, y=y_col, color=color, size=size,
                         title=f"{y_col} vs {x_col}", opacity=0.7)
        st.plotly_chart(fig, use_container_width=True)

    elif viz_type == "Box Plot":
        y_col = st.selectbox("Numeric column", numeric_cols)
        x_col = st.selectbox("Group by (optional)", [None] + cat_cols)
        fig = px.box(df_work, x=x_col, y=y_col, title=f"Box Plot of {y_col}")
        st.plotly_chart(fig, use_container_width=True)

    elif viz_type == "Violin Plot":
        y_col = st.selectbox("Numeric column", numeric_cols, key="viol")
        x_col = st.selectbox("Group by (optional)", [None] + cat_cols, key="viol_g")
        fig = px.violin(df_work, x=x_col, y=y_col, box=True, title=f"Violin Plot of {y_col}")
        st.plotly_chart(fig, use_container_width=True)

    elif viz_type == "Bar Chart (Categorical)":
        if not cat_cols:
            st.warning("No categorical columns found.")
        else:
            col = st.selectbox("Categorical column", cat_cols)
            top_n = st.slider("Show top N categories", 5, 50, 15)
            counts = df_work[col].value_counts().head(top_n).reset_index()
            counts.columns = [col, "Count"]
            fig = px.bar(counts, x=col, y="Count", title=f"Value Counts – {col}", color="Count")
            st.plotly_chart(fig, use_container_width=True)

    elif viz_type == "Correlation Heatmap":
        if len(numeric_cols) < 2:
            st.warning("Need at least 2 numeric columns.")
        else:
            method = st.selectbox("Method", ["pearson", "spearman"])
            corr = df_work[numeric_cols].corr(method=method)
            fig = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r",
                            title="Correlation Heatmap")
            fig.update_layout(height=650)
            st.plotly_chart(fig, use_container_width=True)

    elif viz_type == "Pair Plot (Sampled)":
        if len(numeric_cols) < 2:
            st.warning("Need at least 2 numeric columns.")
        else:
            selected = st.multiselect("Select columns (max 5 recommended)", numeric_cols,
                                      default=numeric_cols[:min(4, len(numeric_cols))])
            sample_size = st.slider("Sample size", 100, min(2000, len(df_work)), 500)
            if len(selected) >= 2:
                sample_df = df_work[selected].dropna().sample(min(sample_size, len(df_work)), random_state=42)
                fig = px.scatter_matrix(sample_df, dimensions=selected, title="Pair Plot (Scatter Matrix)")
                fig.update_layout(height=700)
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("Select at least 2 columns.")

    elif viz_type == "Line Chart":
        if not numeric_cols:
            st.warning("No numeric columns.")
        else:
            y_cols = st.multiselect("Y-axis columns", numeric_cols, default=numeric_cols[:1])
            x_col = st.selectbox("X-axis (optional – uses index if None)", [None] + all_cols)
            if y_cols:
                if x_col:
                    fig = px.line(df_work, x=x_col, y=y_cols, title="Line Chart")
                else:
                    fig = px.line(df_work, y=y_cols, title="Line Chart (Index on X)")
                st.plotly_chart(fig, use_container_width=True)

# =============================================================================
# PAGE: DATA CLEANING
# =============================================================================
elif page == "🧹 Data Cleaning":
    st.markdown('<p class="section-title">Data Cleaning Studio</p>', unsafe_allow_html=True)

    st.info("All cleaning operations are applied to a working copy. Original data remains unchanged until you export.")

    # Current state metrics
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Current Rows", f"{df_work.shape[0]:,}")
    c2.metric("Current Columns", df_work.shape[1])
    c3.metric("Missing Cells", f"{df_work.isnull().sum().sum():,}")
    c4.metric("Duplicates", f"{df_work.duplicated().sum():,}")

    st.markdown("---")

    # ---- Missing Values ----
    with st.expander("🩹 Handle Missing Values", expanded=True):
        missing_cols = df_work.columns[df_work.isnull().any()].tolist()
        if not missing_cols:
            st.success("No missing values to handle.")
        else:
            st.write(f"Columns with missing values: `{missing_cols}`")
            strategy = st.selectbox(
                "Imputation / Drop strategy",
                [
                    "Drop rows with any missing value",
                    "Drop columns with missing values",
                    "Fill numeric with mean",
                    "Fill numeric with median",
                    "Fill numeric with zero",
                    "Fill categorical with mode",
                    "Fill with constant value"
                ]
            )
            constant_val = None
            if strategy == "Fill with constant value":
                constant_val = st.text_input("Constant value to fill")

            if st.button("Apply Missing Value Treatment", type="primary"):
                df_temp = df_work.copy()
                if strategy == "Drop rows with any missing value":
                    df_temp = df_temp.dropna()
                elif strategy == "Drop columns with missing values":
                    df_temp = df_temp.dropna(axis=1)
                elif strategy == "Fill numeric with mean":
                    for col in get_numeric_columns(df_temp):
                        df_temp[col] = df_temp[col].fillna(df_temp[col].mean())
                elif strategy == "Fill numeric with median":
                    for col in get_numeric_columns(df_temp):
                        df_temp[col] = df_temp[col].fillna(df_temp[col].median())
                elif strategy == "Fill numeric with zero":
                    for col in get_numeric_columns(df_temp):
                        df_temp[col] = df_temp[col].fillna(0)
                elif strategy == "Fill categorical with mode":
                    for col in get_categorical_columns(df_temp):
                        mode_val = df_temp[col].mode()
                        if not mode_val.empty:
                            df_temp[col] = df_temp[col].fillna(mode_val[0])
                elif strategy == "Fill with constant value" and constant_val is not None:
                    df_temp = df_temp.fillna(constant_val)

                st.session_state.df_clean = df_temp
                st.success(f"Done! New shape: {df_temp.shape}")
                st.rerun()

    # ---- Drop Columns ----
    with st.expander("🗑️ Drop Columns"):
        cols_to_drop = st.multiselect("Select columns to drop", df_work.columns.tolist())
        if st.button("Drop Selected Columns") and cols_to_drop:
            st.session_state.df_clean = df_work.drop(columns=cols_to_drop)
            st.success(f"Dropped: {cols_to_drop}")
            st.rerun()

    # ---- Remove Duplicates ----
    with st.expander("📑 Remove Duplicate Rows"):
        dup_count = df_work.duplicated().sum()
        st.write(f"Found **{dup_count}** duplicate rows.")
        if dup_count > 0 and st.button("Remove Duplicates"):
            st.session_state.df_clean = df_work.drop_duplicates()
            st.success("Duplicates removed.")
            st.rerun()

    # ---- Encode Categorical ----
    with st.expander("🔤 Encode Categorical Variables"):
        cat_cols = get_categorical_columns(df_work)
        if not cat_cols:
            st.info("No categorical columns found.")
        else:
            cols_encode = st.multiselect("Columns to encode", cat_cols)
            encoding_method = st.radio("Method", ["Label Encoding", "One-Hot Encoding"])
            if st.button("Apply Encoding") and cols_encode:
                df_temp = df_work.copy()
                if encoding_method == "Label Encoding":
                    for col in cols_encode:
                        le = LabelEncoder()
                        df_temp[col] = le.fit_transform(df_temp[col].astype(str))
                else:
                    df_temp = pd.get_dummies(df_temp, columns=cols_encode, drop_first=True)
                st.session_state.df_clean = df_temp
                st.success("Encoding applied.")
                st.rerun()

    # ---- Scale Numeric ----
    with st.expander("📏 Scale Numeric Features"):
        num_cols = get_numeric_columns(df_work)
        if not num_cols:
            st.info("No numeric columns.")
        else:
            cols_scale = st.multiselect("Columns to scale (StandardScaler)", num_cols)
            if st.button("Apply Standard Scaling") and cols_scale:
                df_temp = df_work.copy()
                scaler = StandardScaler()
                df_temp[cols_scale] = scaler.fit_transform(df_temp[cols_scale])
                st.session_state.df_clean = df_temp
                st.success("Scaling applied.")
                st.rerun()

    # ---- Reset ----
    st.markdown("---")
    if st.button("🔄 Reset to Original Data", type="secondary"):
        st.session_state.df_clean = st.session_state.df_original.copy()
        st.success("Data reset to original uploaded file.")
        st.rerun()

# =============================================================================
# PAGE: MODELING
# =============================================================================
elif page == "🤖 Modeling":
    st.markdown('<p class="section-title">Quick Baseline Modeling</p>', unsafe_allow_html=True)
    st.warning("This section builds simple baseline models for rapid insight. For production work, use a proper ML pipeline.")

    numeric_cols = get_numeric_columns(df_work)
    all_cols = df_work.columns.tolist()

    if len(numeric_cols) < 1:
        st.error("Need at least one numeric column for modeling.")
        st.stop()

    target = st.selectbox("Select Target Variable", all_cols)
    feature_candidates = [c for c in all_cols if c != target]
    features = st.multiselect(
        "Select Feature Columns",
        feature_candidates,
        default=[c for c in numeric_cols if c != target][:8]
    )

    if not features:
        st.info("Please select at least one feature.")
        st.stop()

    problem_type = st.radio("Problem Type", ["Classification", "Regression"], horizontal=True)
    test_size = st.slider("Test size", 0.1, 0.4, 0.2, 0.05)

    if st.button("🚀 Train Baseline Model", type="primary"):
        with st.spinner("Preparing data and training..."):
            data = df_work[features + [target]].dropna()

            X = data[features]
            y = data[target]

            # Simple preprocessing: encode object columns in features
            for col in X.select_dtypes(include=["object", "category"]).columns:
                le = LabelEncoder()
                X[col] = le.fit_transform(X[col].astype(str))

            # Encode target for classification if needed
            if problem_type == "Classification" and y.dtype == "object":
                le_y = LabelEncoder()
                y = le_y.fit_transform(y.astype(str))

            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=42
            )

            if problem_type == "Classification":
                model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
                model.fit(X_train, y_train)
                preds = model.predict(X_test)

                acc = accuracy_score(y_test, preds)
                st.success(f"**Accuracy: {acc:.4f}**")

                st.subheader("Classification Report")
                report = classification_report(y_test, preds, output_dict=True)
                st.dataframe(pd.DataFrame(report).T.style.format("{:.3f}"), use_container_width=True)

                st.subheader("Confusion Matrix")
                cm = confusion_matrix(y_test, preds)
                fig = px.imshow(cm, text_auto=True, color_continuous_scale="Blues",
                                title="Confusion Matrix")
                st.plotly_chart(fig, use_container_width=True)

            else:  # Regression
                model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
                model.fit(X_train, y_train)
                preds = model.predict(X_test)

                rmse = np.sqrt(mean_squared_error(y_test, preds))
                mae = mean_absolute_error(y_test, preds)
                r2 = r2_score(y_test, preds)

                c1, c2, c3 = st.columns(3)
                c1.metric("RMSE", f"{rmse:.4f}")
                c2.metric("MAE", f"{mae:.4f}")
                c3.metric("R² Score", f"{r2:.4f}")

                # Pred vs Actual
                fig = px.scatter(
                    x=y_test, y=preds,
                    labels={"x": "Actual", "y": "Predicted"},
                    title="Predicted vs Actual"
                )
                fig.add_trace(go.Scatter(
                    x=[y_test.min(), y_test.max()],
                    y=[y_test.min(), y_test.max()],
                    mode="lines", name="Ideal", line=dict(dash="dash", color="red")
                ))
                st.plotly_chart(fig, use_container_width=True)

            # Feature Importance
            st.subheader("Feature Importance")
            imp = pd.DataFrame({
                "Feature": features,
                "Importance": model.feature_importances_
            }).sort_values("Importance", ascending=False)

            fig = px.bar(imp, x="Importance", y="Feature", orientation="h",
                         title="Random Forest Feature Importance")
            st.plotly_chart(fig, use_container_width=True)

# =============================================================================
# PAGE: EXPORT
# =============================================================================
elif page == "📥 Export":
    st.markdown('<p class="section-title">Export Data & Reports</p>', unsafe_allow_html=True)

    st.subheader("Current Working Dataset")
    st.write(f"Shape: **{df_work.shape[0]:,}** rows × **{df_work.shape[1]}** columns")
    st.dataframe(df_work.head(20), use_container_width=True)

    st.markdown("---")

    # CSV download
    csv_buffer = io.StringIO()
    df_work.to_csv(csv_buffer, index=False)
    st.download_button(
        label="⬇️ Download Cleaned Data (CSV)",
        data=csv_buffer.getvalue(),
        file_name="cleaned_data.csv",
        mime="text/csv",
        type="primary"
    )

    # Excel download
    excel_buffer = io.BytesIO()
    with pd.ExcelWriter(excel_buffer, engine="openpyxl") as writer:
        df_work.to_excel(writer, index=False, sheet_name="Cleaned Data")
        # Add a simple info sheet
        info = dataframe_info(df_work)
        info.to_excel(writer, index=False, sheet_name="Column Info")
    st.download_button(
        label="⬇️ Download Cleaned Data (Excel)",
        data=excel_buffer.getvalue(),
        file_name="cleaned_data.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    )

    st.markdown("---")
    st.subheader("Quick Summary Report")
    report = f"""
# Data Summary Report
**File:** {uploaded_file.name}
**Generated by:** Data Science Workbench

## Shape
- Rows: {df_work.shape[0]:,}
- Columns: {df_work.shape[1]}

## Column Types
- Numeric: {len(get_numeric_columns(df_work))}
- Categorical: {len(get_categorical_columns(df_work))}

## Missing Values
- Total missing cells: {df_work.isnull().sum().sum():,}

## Duplicate Rows
- {df_work.duplicated().sum():,}
"""
    st.download_button(
        label="⬇️ Download Summary Report (Markdown)",
        data=report,
        file_name="data_summary_report.md",
        mime="text/markdown"
    )

# -----------------------------------------------------------------------------
# Footer
# -----------------------------------------------------------------------------
st.markdown("---")
st.markdown(
    "<div style='text-align:center; color:#94A3B8; font-size:0.85rem;'>"
    "Data Science Workbench • Built with Streamlit • Ready for professional use"
    "</div>",
    unsafe_allow_html=True
)

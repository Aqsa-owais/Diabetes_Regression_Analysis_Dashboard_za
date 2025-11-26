import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import numpy as np
import warnings
from scipy import stats

warnings.filterwarnings(action='ignore', category=UserWarning)

st.set_page_config(page_title="Diabetes Regression Dashboard", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
    .main {
        background-color: #f8f9fa;
    }
    .stMetric {
        background-color: white;
        padding: 15px;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.05);
    }
    h1 {
        color: #2c3e50;
        font-weight: 600;
    }
    h2 {
        color: #34495e;
        font-weight: 500;
    }
    h3 {
        color: #7f8c8d;
        font-weight: 500;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 10px;
    }
    .stTabs [data-baseweb="tab"] {
        background-color: white;
        border-radius: 8px;
        padding: 10px 20px;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    diabetes = load_diabetes()
    df = pd.DataFrame(data=diabetes.data, columns=diabetes.feature_names)
    df['Target'] = diabetes.target
    return df, diabetes

@st.cache_data
def prepare_data(df):
    df_processed = df.copy()
    df_processed['Target'] = np.log1p(df_processed['Target'])
    return df_processed

@st.cache_data
def train_models(df_processed):
    X = df_processed.drop('Target', axis=1)
    y = df_processed['Target']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    lr = LinearRegression()
    lr.fit(X_train, y_train)
    y_pred_lr = lr.predict(X_test)

    ridge = Ridge(alpha=1.0)
    ridge.fit(X_train, y_train)
    y_pred_ridge = ridge.predict(X_test)

    lasso = Lasso(alpha=0.01)
    lasso.fit(X_train, y_train)
    y_pred_lasso = lasso.predict(X_test)

    results = {
        'Linear Regression': {
            'MSE': mean_squared_error(y_test, y_pred_lr),
            'RMSE': np.sqrt(mean_squared_error(y_test, y_pred_lr)),
            'MAE': mean_absolute_error(y_test, y_pred_lr),
            'R²': r2_score(y_test, y_pred_lr),
            'predictions': y_pred_lr
        },
        'Ridge': {
            'MSE': mean_squared_error(y_test, y_pred_ridge),
            'RMSE': np.sqrt(mean_squared_error(y_test, y_pred_ridge)),
            'MAE': mean_absolute_error(y_test, y_pred_ridge),
            'R²': r2_score(y_test, y_pred_ridge),
            'predictions': y_pred_ridge
        },
        'Lasso': {
            'MSE': mean_squared_error(y_test, y_pred_lasso),
            'RMSE': np.sqrt(mean_squared_error(y_test, y_pred_lasso)),
            'MAE': mean_absolute_error(y_test, y_pred_lasso),
            'R²': r2_score(y_test, y_pred_lasso),
            'predictions': y_pred_lasso
        }
    }

    return results, y_test

df, diabetes = load_data()

st.title("Diabetes Regression Analysis Dashboard")
st.markdown("### Comprehensive analysis of diabetes dataset with Linear, Ridge, and Lasso regression models")

st.sidebar.header("Navigation")
page = st.sidebar.radio("Select Section", ["Dataset Overview", "Exploratory Data Analysis", "Model Results", "Model Comparison"])

if page == "Dataset Overview":
    st.header("Dataset Overview")

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Samples", df.shape[0])
    with col2:
        st.metric("Features", df.shape[1] - 1)
    with col3:
        st.metric("Target Variable", "1")
    with col4:
        st.metric("Dataset", "Diabetes")

    st.subheader("Dataset Preview")
    tab1, tab2, tab3 = st.tabs(["First 5 Rows", "Last 5 Rows", "Statistical Summary"])

    with tab1:
        st.dataframe(df.head(), use_container_width=True)

    with tab2:
        st.dataframe(df.tail(), use_container_width=True)

    with tab3:
        st.dataframe(df.describe(), use_container_width=True)

    st.subheader("Dataset Information")
    col1, col2 = st.columns(2)

    with col1:
        st.write("**Feature Names:**")
        st.write(list(df.columns))

    with col2:
        st.write("**Data Types:**")
        st.dataframe(df.dtypes, use_container_width=True)

elif page == "Exploratory Data Analysis":
    st.header("Exploratory Data Analysis")

    st.subheader("Target Variable Analysis")

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Mean", f"{df['Target'].mean():.2f}")
    with col2:
        st.metric("Std Dev", f"{df['Target'].std():.2f}")
    with col3:
        st.metric("Min", f"{df['Target'].min():.2f}")
    with col4:
        st.metric("Max", f"{df['Target'].max():.2f}")

    tab1, tab2, tab3, tab4 = st.tabs(["Target Distribution", "Histogram", "Correlation Matrix", "Normality Analysis"])

    with tab1:
        st.subheader("Value Counts of Target Variable")
        fig, ax = plt.subplots(figsize=(10, 6))
        df.Target.value_counts().plot(kind='line', color='plum', ax=ax)
        ax.set_title("Value Counts Of The Target Variable", fontsize=14, fontweight='bold')
        ax.set_xlabel("Frequency", fontsize=12)
        ax.set_ylabel("Counts", fontsize=12)
        ax.grid(True, alpha=0.3)
        st.pyplot(fig)

    with tab2:
        st.subheader("Target Distribution with Colored Bins")
        fig, ax = plt.subplots(figsize=(10, 6))
        counts, bins, patches = ax.hist(df['Target'], bins=10)
        colors = ['plum', 'lightblue', 'lightgreen', 'salmon', 'orange', 'violet', 'khaki', 'lightcoral', 'turquoise', 'gold']
        for patch, color in zip(patches, colors):
            patch.set_facecolor(color)
        ax.set_title("Target Distribution with Colored Bins", fontsize=14, fontweight='bold')
        ax.set_xlabel("Target", fontsize=12)
        ax.set_ylabel("Frequency", fontsize=12)
        ax.grid(color='#666666', linestyle='--', linewidth=1, alpha=0.3)
        st.pyplot(fig)

    with tab3:
        st.subheader("Correlation Matrix")
        fig, ax = plt.subplots(figsize=(12, 10))
        corr_matrix = df.corr()
        sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap='coolwarm', ax=ax)
        ax.set_title("Correlation Matrix for Diabetes Dataset", fontsize=14, fontweight='bold')
        st.pyplot(fig)

    with tab4:
        st.subheader("Normality Analysis")

        col1, col2 = st.columns(2)
        with col1:
            st.write("**Before Log Transformation:**")
            st.metric("Skewness", f"{df['Target'].skew():.4f}")
            st.metric("Kurtosis", f"{df['Target'].kurt():.4f}")

        df_processed = prepare_data(df)
        with col2:
            st.write("**After Log Transformation:**")
            st.metric("Skewness", f"{df_processed['Target'].skew():.4f}")
            st.metric("Kurtosis", f"{df_processed['Target'].kurt():.4f}")

        col1, col2 = st.columns(2)

        with col1:
            st.write("**Before Transformation**")
            fig, ax = plt.subplots(figsize=(8, 6))
            sns.histplot(df['Target'], kde=True, stat='density', ax=ax)
            mu, sigma = stats.norm.fit(df['Target'])
            xmin, xmax = ax.get_xlim()
            x = np.linspace(xmin, xmax, 100)
            p = stats.norm.pdf(x, mu, sigma)
            ax.plot(x, p, 'r-', linewidth=2, label=f'Normal dist. ($\mu=$ {mu:.2f}, $\sigma=$ {sigma:.2f})')
            ax.set_ylabel('Frequency', fontsize=12)
            ax.legend()
            ax.grid(True, alpha=0.3)
            st.pyplot(fig)

        with col2:
            st.write("**After Transformation**")
            fig, ax = plt.subplots(figsize=(8, 6))
            sns.histplot(df_processed['Target'], kde=True, stat='density', ax=ax)
            mu, sigma = stats.norm.fit(df_processed['Target'])
            xmin, xmax = ax.get_xlim()
            x = np.linspace(xmin, xmax, 100)
            p = stats.norm.pdf(x, mu, sigma)
            ax.plot(x, p, 'r-', linewidth=2, label=f'Normal dist. ($\mu=$ {mu:.2f}, $\sigma=$ {sigma:.2f})')
            ax.set_ylabel('Frequency', fontsize=12)
            ax.legend()
            ax.grid(True, alpha=0.3)
            st.pyplot(fig)

elif page == "Model Results":
    st.header("Machine Learning Model Results")

    df_processed = prepare_data(df)
    results, y_test = train_models(df_processed)

    model_choice = st.selectbox("Select Model", ["Linear Regression", "Ridge", "Lasso"])

    st.subheader(f"{model_choice} Performance Metrics")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("MSE", f"{results[model_choice]['MSE']:.6f}")
    with col2:
        st.metric("RMSE", f"{results[model_choice]['RMSE']:.6f}")
    with col3:
        st.metric("MAE", f"{results[model_choice]['MAE']:.6f}")
    with col4:
        st.metric("R² Score", f"{results[model_choice]['R²']:.6f}")

    st.subheader("Prediction vs Actual Values")
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.scatter(y_test, results[model_choice]['predictions'], alpha=0.6, color='steelblue', edgecolors='k', s=80)
    ax.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
    ax.set_xlabel('Actual Values', fontsize=12, fontweight='bold')
    ax.set_ylabel('Predicted Values', fontsize=12, fontweight='bold')
    ax.set_title(f'{model_choice}: Prediction vs Actual', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    st.pyplot(fig)

    st.subheader("Residual Plot")
    residuals = y_test - results[model_choice]['predictions']
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.scatter(results[model_choice]['predictions'], residuals, alpha=0.6, color='coral', edgecolors='k', s=80)
    ax.axhline(y=0, color='r', linestyle='--', lw=2)
    ax.set_xlabel('Predicted Values', fontsize=12, fontweight='bold')
    ax.set_ylabel('Residuals', fontsize=12, fontweight='bold')
    ax.set_title(f'{model_choice}: Residual Plot', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    st.pyplot(fig)

elif page == "Model Comparison":
    st.header("Model Comparison")

    df_processed = prepare_data(df)
    results, y_test = train_models(df_processed)

    comparison_df = pd.DataFrame({
        "MSE": [results['Linear Regression']['MSE'], results['Ridge']['MSE'], results['Lasso']['MSE']],
        "RMSE": [results['Linear Regression']['RMSE'], results['Ridge']['RMSE'], results['Lasso']['RMSE']],
        "MAE": [results['Linear Regression']['MAE'], results['Ridge']['MAE'], results['Lasso']['MAE']],
        "R²": [results['Linear Regression']['R²'], results['Ridge']['R²'], results['Lasso']['R²']]
    }, index=["Linear Regression", "Ridge", "Lasso"])

    st.subheader("Performance Metrics Comparison Table")
    st.dataframe(comparison_df.style.highlight_max(axis=0, subset=['R²'], color='lightgreen')
                                    .highlight_min(axis=0, subset=['MSE', 'RMSE', 'MAE'], color='lightgreen'),
                 use_container_width=True)

    st.subheader("Visual Comparison")

    col1, col2 = st.columns(2)

    with col1:
        fig, ax = plt.subplots(figsize=(10, 6))
        metrics = ['MSE', 'RMSE', 'MAE']
        x = np.arange(len(metrics))
        width = 0.25

        ax.bar(x - width, [comparison_df.loc['Linear Regression', m] for m in metrics], width, label='Linear Regression', color='steelblue')
        ax.bar(x, [comparison_df.loc['Ridge', m] for m in metrics], width, label='Ridge', color='coral')
        ax.bar(x + width, [comparison_df.loc['Lasso', m] for m in metrics], width, label='Lasso', color='mediumseagreen')

        ax.set_xlabel('Metrics', fontsize=12, fontweight='bold')
        ax.set_ylabel('Values', fontsize=12, fontweight='bold')
        ax.set_title('Error Metrics Comparison', fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(metrics)
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')
        st.pyplot(fig)

    with col2:
        fig, ax = plt.subplots(figsize=(10, 6))
        models = ['Linear Regression', 'Ridge', 'Lasso']
        r2_scores = [comparison_df.loc[m, 'R²'] for m in models]
        colors = ['steelblue', 'coral', 'mediumseagreen']

        ax.bar(models, r2_scores, color=colors, edgecolor='black', linewidth=1.5)
        ax.set_ylabel('R² Score', fontsize=12, fontweight='bold')
        ax.set_title('R² Score Comparison', fontsize=14, fontweight='bold')
        ax.set_ylim([min(r2_scores) - 0.01, max(r2_scores) + 0.01])
        ax.grid(True, alpha=0.3, axis='y')

        for i, v in enumerate(r2_scores):
            ax.text(i, v + 0.001, f'{v:.6f}', ha='center', va='bottom', fontweight='bold')

        st.pyplot(fig)

    st.subheader("Best Model")
    best_model = comparison_df['R²'].idxmax()
    st.success(f"Based on R² Score, **{best_model}** performs the best with an R² of {comparison_df.loc[best_model, 'R²']:.6f}")

st.sidebar.markdown("---")
st.sidebar.info("This dashboard displays the complete analysis from the Colab notebook including Linear Regression, Ridge, and Lasso models.")

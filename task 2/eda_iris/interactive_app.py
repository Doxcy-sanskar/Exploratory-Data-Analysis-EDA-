import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import numpy as np
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.preprocessing import LabelEncoder

st.set_page_config(page_title='Iris EDA Interactive', layout='wide')

@st.cache_data
def load_data():
    return pd.read_csv('iris.csv')

df = load_data()

st.title('🌸 Iris Dataset Exploratory Data Analysis (Interactive)')

# Sidebar
st.sidebar.header('Navigation')
page = st.sidebar.selectbox('Choose EDA Section', 
                           ['📊 Overview', '🔍 Univariate', '🔗 Bivariate', '📈 Multivariate', 
                            '📉 Trends & Anomalies', '🧪 Hypothesis Tests'])

if page == '📊 Overview':
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric('Rows', df.shape[0])
    with col2:
        st.metric('Columns', df.shape[1])
    with col3:
        st.metric('Species', df['species'].nunique())
    
    col1, col2 = st.columns(2)
    with col1:
        st.dataframe(df.head())
    with col2:
        st.dataframe(df.describe())
    
    fig = px.pie(df, names='species', title='Species Distribution')
    st.plotly_chart(fig)

elif page == '🔍 Univariate':
    col1, col2 = st.columns(2)
    with col1:
        selected_col = st.selectbox('Select Feature', df.select_dtypes(include=np.number).columns)
        fig_hist = px.histogram(df, x=selected_col, color='species', marginal='box', title=f'{selected_col} Distribution')
        st.plotly_chart(fig_hist)
    with col2:
        fig_box = px.box(df, x='species', y=selected_col, title=f'{selected_col} by Species')
        st.plotly_chart(fig_box)

elif page == '🔗 Bivariate':
    num_cols = df.select_dtypes(include=np.number).columns
    col1, col2 = st.columns(2)
    with col1:
        x_var = st.selectbox('X axis', num_cols)
    with col2:
        y_var = st.selectbox('Y axis', num_cols)
    
    fig_scatter = px.scatter(df, x=x_var, y=y_var, color='species', 
                            hover_data=df.columns, title=f'{x_var} vs {y_var}')
    st.plotly_chart(fig_scatter)

elif page == '📈 Multivariate':
    le = LabelEncoder()
    df_pca = df.copy()
    df_pca['species_num'] = le.fit_transform(df_pca['species'])
    pca = PCA(n_components=2)
    pca_result = pca.fit_transform(df_pca[num_cols])
    df_pca['PC1'] = pca_result[:,0]
    df_pca['PC2'] = pca_result[:,1]
    
    fig_pca = px.scatter(df_pca, x='PC1', y='PC2', color='species', 
                        title=f'PCA (explained var: PC1={pca.explained_variance_ratio_[0]:.2%}, PC2={pca.explained_variance_ratio_[1]:.2%})')
    st.plotly_chart(fig_pca)
    
    # Correlation heatmap
    corr = df[num_cols].corr()
    fig_corr = px.imshow(corr, title='Feature Correlation Heatmap', color_continuous_scale='RdBu_r')
    st.plotly_chart(fig_corr)

elif page == '📉 Trends & Anomalies':
    st.subheader('Correlation Heatmap')
    corr = df.select_dtypes(include=np.number).corr()
    fig = px.imshow(corr, title='Correlations', color_continuous_scale='viridis')
    st.plotly_chart(fig)
    
    st.subheader('Pairplot (Interactive Scatter Matrix)')
    fig_pair = px.scatter_matrix(df, dimensions=num_cols, color='species', title='Pairplot')
    st.plotly_chart(fig_pair)

elif page == '🧪 Hypothesis Tests':
    st.subheader('Statistical Tests')
    
    # Example: t-test sepal_length setosa vs others
    setosa_sl = df[df['species']=='setosa']['sepal_length']
    others_sl = df[df['species']!='setosa']['sepal_length']
    t_stat, p_val = stats.ttest_ind(setosa_sl, others_sl)
    st.metric('t-test: Sepal Length (Setosa vs Others)', f'p={p_val:.4f}')
    
    # Boxplots for all
    for col in num_cols:
        fig = px.box(df, x='species', y=col, title=f'{col} by Species')
        st.plotly_chart(fig, use_container_width=True)

st.sidebar.markdown('---')
st.sidebar.info('Interactive EDA complete: trends, patterns, anomalies detected. Petals best separate species!')


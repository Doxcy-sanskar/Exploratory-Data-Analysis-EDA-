import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from scipy import stats
import plotly.express as px
import plotly.graph_objects as go
from sklearn.preprocessing import LabelEncoder
from sklearn.decomposition import PCA

# Load data
df = pd.read_csv('iris.csv')

print('Dataset Shape:', df.shape)
print('\\nData Types:\\n', df.dtypes)
print('\\nMissing Values:\\n', df.isnull().sum())
print('\\nBasic Stats:\\n', df.describe())

print('\\nClass Distribution:\\n', df['species'].value_counts())

# Test hypothesis: Petal length differs by species (ANOVA)
setosa = df[df['species']=='setosa']['petal_length']
versicolor = df[df['species']=='versicolor']['petal_length']
virginica = df[df['species']=='virginica']['petal_length']
f_stat, p_val = stats.f_oneway(setosa, versicolor, virginica)
print(f'\\nHypothesis Test (Petal Length by Species): F={f_stat:.2f}, p={p_val:.4f} (p<0.05: significant)')

# Correlation
corr = df.select_dtypes(include=np.number).corr()
print('\\nCorrelation Matrix:\\n', corr)

# Outliers (simple IQR)
for col in df.select_dtypes(include=np.number).columns:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    outliers = df[(df[col] < Q1 - 1.5*IQR) | (df[col] > Q3 + 1.5*IQR)][col]
    print(f'{col} outliers: {len(outliers)}')

print('\\nEDA Complete. Run interactive_app.py for UI.')


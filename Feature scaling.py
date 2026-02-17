import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler, MinMaxScaler
data = {
    'Age': [25, 32, 47, 51, 62, 23, 36, 45, 52, 28],
    'Salary': [50000, 60000, 80000, 120000, 150000, 45000, 70000, 90000, 130000, 48000]}
df = pd.DataFrame(data)
print("Original Data:")
print(df)

# Standardization (Mean=0, Std=1)
scaler_standard = StandardScaler()
df_standardized = pd.DataFrame(scaler_standard.fit_transform(df), columns=df.columns)
print("\nStandardized Data:")
print(df_standardized)

# Normalization (Range 0 to 1)
scaler_minmax = MinMaxScaler()
df_normalized = pd.DataFrame(scaler_minmax.fit_transform(df), columns=df.columns)
print("\nNormalized Data:")
print(df_normalized)

#histograms
features = ['Age', 'Salary']

for feature in features:
    plt.figure(figsize=(15,4))
    
    plt.subplot(1,3,1)
    plt.hist(df[feature], bins=5, color='skyblue', edgecolor='black')
    plt.title(f'Original {feature}')
    
    plt.subplot(1,3,2)
    plt.hist(df_standardized[feature], bins=5, color='salmon', edgecolor='black')
    plt.title(f'Standardized {feature}')
    
    plt.subplot(1,3,3)
    plt.hist(df_normalized[feature], bins=5, color='lightgreen', edgecolor='black')
    plt.title(f'Normalized {feature}')
    plt.show()

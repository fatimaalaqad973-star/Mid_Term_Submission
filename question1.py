import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler

data = {
    'Age': [22, 25, np.nan, 35, 40, 28, 50, 45, 30, np.nan],
    'Salary': [2500, 3000, 4000, np.nan, 6000,
               3500, 8000, 7500, 4200, 5000],
    'Experience': [1, 2, 3, 8, 12, 4, 20, 15, 5, 7],
    'Purchased': [0, 0, 0, 1, 1, 0, 1, 1, 0, 1]
}

df = pd.DataFrame(data)

# 1. Identify missing values
print("Missing Values:")
print(df.isnull().sum())

# 2. Replace missing values using median
df['Age'] = df['Age'].fillna(df['Age'].median())
df['Salary'] = df['Salary'].fillna(df['Salary'].median())

# 3. Detect outliers using IQR
for col in ['Age', 'Salary', 'Experience']:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1

    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR

    outliers = df[(df[col] < lower) | (df[col] > upper)]
    print(f"\nOutliers in {col}:")
    print(outliers[col].tolist())

# 4. Normalize Age and Salary
scaler = MinMaxScaler()
df[['Age', 'Salary']] = scaler.fit_transform(
    df[['Age', 'Salary']]
)

# 5. Create new feature
df['Salary_Per_Experience'] = (
    df['Salary'] / df['Experience']
)

# 6. Separate input and target
X = df.drop('Purchased', axis=1)
y = df['Purchased']

print("\nFinal Dataset:")
print(df)

print("\nInput Features:")
print(X)

print("\nTarget:")
print(y)

# 7. Explain preprocessing
print("\nPreprocessing improves data quality and model performance.")
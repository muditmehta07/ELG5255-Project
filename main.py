import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

df = pd.read_excel("dataset.xlsx")
df = df.dropna()
df.head()

targets = ["Robot_ProtectiveStop", "grip_lost"]

X = df.iloc[:, 2:-3]
y = df[targets].copy()
y = y.astype("int64")

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train.to_numpy())
X_test_scaled = scaler.fit_transform(X_test.to_numpy())
y_train_scaled = y_train.astype(float).to_numpy()
y_test_scaled = y_test.astype(float).to_numpy()

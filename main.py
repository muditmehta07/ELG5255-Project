
import pandas as pd
from sklearn.model_selection import train_test_split

df = pd.read_excel("dataset.xlsx")
df = df.dropna()
df.head()

targets = ["Robot_ProtectiveStop", "grip_lost"]

X = df.iloc[:, 2:-3]
y = df[targets]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
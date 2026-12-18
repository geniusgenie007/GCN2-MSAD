import pandas as pd

df = pd.read_csv("predictions_gcptranse_with_transe.csv")
print("[INFO] Column names:", df.columns.tolist())
print(df.head())

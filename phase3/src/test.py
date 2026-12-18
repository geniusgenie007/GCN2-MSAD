import pandas as pd

cicids = pd.read_csv("../data/flows/cicids2017_combined_cleaned.csv", nrows=5)
print("CICIDS2017 columns:\n", cicids.columns)

ctu13 = pd.read_csv("../data/flows/ctu13_combined_cleaned.csv", nrows=5)
print("\nCTU13 columns:\n", ctu13.columns)

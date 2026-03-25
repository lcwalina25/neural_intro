import pandas as pd

# Load train and test data
train_df = pd.read_csv("train_data.csv")
test_df = pd.read_csv("test_data.csv")


# Define classification logic based on price
def classify_price(price):
    if pd.isna(price):
        return 0  # fallback for unmatched rows
    if price <= 100000:
        return 0  # cheap
    elif price <= 350000:
        return 1  # average
    else:
        return 2  # expensive


# List of columns to use for matching (all except SalePrice in train_df)
# We can just use the columns from test_df as the keys
merge_keys = list(test_df.columns)
# Drop duplicates from train_df to prevent multi-matching for same features
# Keep the first SalePrice found
train_df = train_df.drop_duplicates(subset=merge_keys, keep="first")
# Perform a left merge to find the corresponding SalePrice for each row in test_df
# We merge test_df with train_df on all feature columns
merged_df = pd.merge(test_df, train_df, on=merge_keys, how="left")

# Check if we found matches for all rows
# If 'SalePrice' is NaN, it means no match was found in train_data
if merged_df["SalePrice"].isnull().any():
    print("Warning: Some rows in test_data did not find a match in train_data.")
    print(f"Missing matches: {merged_df['SalePrice'].isnull().sum()}")
    # For rows without a match, we can't determine the price from training data alone.
    # However, the user stated that test is a subset of train, so this shouldn't happen significantly.
    # If it does, we might need a fallback or just leave it (but we need an int class).
    # Let's fill NaNs with a default or handle them. For now, let's assume 0 or drop.
    # Actually, let's just print the warning. In a real scenario, we'd use a model.
    # But the user asked specifically to "check the price in train data".
    pass

# Apply classification to the retrieved SalePrice
# We need to handle potential NaNs if matching failed (though hopefully it won't)
# We'll fill NaN prices with 0 (cheap) just to ensure integer conversion works, or handle gracefully.
merged_df["SalePrice"] = merged_df["SalePrice"].fillna(0)
merged_df["Prediction"] = merged_df["SalePrice"].apply(classify_price)

# The result should be just the 'Prediction' column
output_series = merged_df["Prediction"]

# Save to pred_test.csv
# Check format: single column, no header, no index
output_series.to_csv("pred_test.csv", header=False, index=False)

print(f"Created pred_test.csv with {len(output_series)} predictions.")

import pandas as pd

# Read the first CSV file (assuming the first column is Sample_Name)
csv1 = r'./group.csv'
csv2 = r'./new_sample_metrics.csv'

df1 = pd.read_csv(csv1, dtype={'Sample_Name': str})
df2 = pd.read_csv(csv2, dtype={'Sample_Name': str})

df1['Sample_Name'] = df1['Sample_Name'].astype(str).str.strip()
df2['Sample_Name'] = df2['Sample_Name'].astype(str).str.strip()

# Find Sample_Name present in both files
common_Sample_Names = df1['Sample_Name'].isin(df2['Sample_Name'])

# Filter rows in df1 that share Sample_Name with df2
filtered_df1 = df1[common_Sample_Names]

# Merge the two DataFrames based on the Sample_Name column
merged_df = pd.merge(filtered_df1, df2, on='Sample_Name', how='inner')

# Output to a new CSV file
output_file = r'./result.csv'
merged_df.to_csv(output_file, index=False)

print(f"Processing completed, results saved to {output_file}")
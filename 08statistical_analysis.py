# -*- coding: utf-8 -*-
"""
Read CSV file for statistical analysis:
1. Homogeneity of variance test (Levene's test)
2. Descriptive statistics (mean, min/max, quartiles, variance)
3. Statistical test: independent t-test for 2 groups; one-way ANOVA + Tukey HSD post hoc test for >2 groups
4. Summarize all results into a single CSV file (plotting removed)
"""
import pandas as pd
import numpy as np
from scipy import stats
from statsmodels.stats.multicomp import pairwise_tukeyhsd
import warnings
warnings.filterwarnings('ignore')

# ===================== Configuration =====================
csv_path = r'./result.csv'
stats_output_path = r'./statistical_analysis.csv'

# Column names (adjust according to your actual file)
file_col = 'Sample_Name'
group_col = 'group'
metric_col = 'Cluster_0_Euclidean_Distance'

# ===================== Data Loading and Preprocessing =====================
def load_and_check_data(csv_path, file_col, group_col, metric_col):
    """Load CSV and validate data"""
    df = pd.read_csv(csv_path, encoding='utf-8')

    # Rename columns if no header
    if df.columns.tolist() == [0, 1, 2]:
        df.rename(columns={0: file_col, 1: group_col, 2: metric_col}, inplace=True)

    # Check required columns
    required_cols = [file_col, group_col, metric_col]
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"Missing required column in CSV: {col}, current columns: {df.columns.tolist()}")

    # Handle missing values
    print(f"Original rows: {len(df)}")
    df = df.dropna(subset=required_cols)
    print(f"Rows after removing missing values: {len(df)}")

    # Convert metric to numeric
    df[metric_col] = pd.to_numeric(df[metric_col], errors='coerce')
    df = df.dropna(subset=[metric_col])
    print(f"Rows after converting to numeric and removing invalid values: {len(df)}")

    # Check group count
    groups = df[group_col].unique()
    if len(groups) < 2:
        raise ValueError(f"Insufficient groups (only {len(groups)}), at least 2 groups required for testing")

    print(f"\nValid groups: {groups}")
    return df

# ===================== Descriptive Statistics =====================
def calculate_descriptive_stats(df, group_col, metric_col):
    """Calculate descriptive stats: mean, min, max, quartiles, variance"""
    stats_df = df.groupby(group_col)[metric_col].agg([
        'mean',
        'min',
        'max',
        lambda x: np.percentile(x, 25),
        lambda x: np.percentile(x, 50),
        lambda x: np.percentile(x, 75),
        'var'
    ])
    stats_df.columns = ['Mean', 'Min', 'Max', 'Q1', 'Median', 'Q3', 'Variance']
    stats_df = stats_df.round(4)
    stats_df.reset_index(inplace=True)
    stats_df.rename(columns={group_col: 'Group'}, inplace=True)
    return stats_df

# ===================== Statistical Tests =====================
def run_statistical_tests(df, group_col, metric_col):
    """
    Perform statistical tests:
    - Levene's test for homogeneity of variance
    - 2 groups: independent t-test
    - >2 groups: one-way ANOVA + Tukey HSD post hoc test
    Return formatted test results DataFrame
    """
    groups = df[group_col].unique()
    results = {}

    # 1. Levene's test
    group_data = [df[df[group_col] == g][metric_col].values for g in groups]
    levene_stat, levene_p = stats.levene(*group_data)
    levene_result = {
        'Test_Type': "Levene's Test",
        'Group1': '-',
        'Group2': '-',
        'Statistic': round(levene_stat, 4),
        'p_value': round(levene_p, 4),
        'Conclusion': 'Variances equal' if levene_p > 0.05 else 'Variances unequal',
        'Mean_Difference': '-',
        '95%CI': '-'
    }
    results['levene'] = levene_result

    # 2. Choose test based on group count
    if len(groups) == 2:
        # Independent t-test
        g1 = df[df[group_col] == groups[0]][metric_col].values
        g2 = df[df[group_col] == groups[1]][metric_col].values
        t_stat, t_p = stats.ttest_ind(g1, g2, equal_var=(levene_p > 0.05))

        t_result = {
            'Test_Type': 'Independent t-test',
            'Group1': groups[0],
            'Group2': groups[1],
            'Statistic': round(t_stat, 4),
            'p_value': round(t_p, 4),
            'Conclusion': 'No significant difference' if t_p > 0.05 else 'Significant difference',
            'Mean_Difference': round(g1.mean() - g2.mean(), 4),
            '95%CI': '-'
        }
        results['t_test'] = t_result
    else:
        # One-way ANOVA
        f_stat, anova_p = stats.f_oneway(*group_data)
        anova_result = {
            'Test_Type': 'One-way ANOVA',
            'Group1': '-',
            'Group2': '-',
            'Statistic': round(f_stat, 4),
            'p_value': round(anova_p, 4),
            'Conclusion': 'No significant difference' if anova_p > 0.05 else 'Significant difference between groups',
            'Mean_Difference': '-',
            '95%CI': '-'
        }
        results['anova'] = anova_result

        # Tukey HSD
        try:
            tukey = pairwise_tukeyhsd(endog=df[metric_col], groups=df[group_col], alpha=0.05)
            tukey_df = pd.DataFrame(data=tukey._results_table.data[1:],
                                   columns=tukey._results_table.data[0])

            tukey_list = []
            for _, row in tukey_df.iterrows():
                tukey_list.append({
                    'Test_Type': 'Tukey HSD Post Hoc',
                    'Group1': row['group1'],
                    'Group2': row['group2'],
                    'Statistic': '-',
                    'p_value': round(row['p-adj'], 4),
                    'Conclusion': 'No significant difference' if row['p-adj'] > 0.05 else 'Significant difference',
                    'Mean_Difference': round(row['meandiff'], 4),
                    '95%CI': f"[{round(row['lower'], 4)}, {round(row['upper'], 4)}]"
                })
            results['tukey'] = tukey_list
        except Exception as e:
            print(f"\nWarning: Tukey HSD failed: {str(e)}")
            results['tukey'] = []

    # Combine test results
    test_dfs = []
    test_dfs.append(pd.DataFrame([results['levene']]))
    if 't_test' in results:
        test_dfs.append(pd.DataFrame([results['t_test']]))
    if 'anova' in results:
        test_dfs.append(pd.DataFrame([results['anova']]))
    if 'tukey' in results and len(results['tukey']) > 0:
        test_dfs.append(pd.DataFrame(results['tukey']))

    test_df = pd.concat(test_dfs, ignore_index=True)
    return test_df

# ===================== Merge and Save Results =====================
def merge_and_save_results(desc_df, test_df, output_path):
    """Merge descriptive stats and test results, save to CSV"""
    desc = desc_df.copy()
    desc['Data_Type'] = 'Descriptive_Statistics'

    test = test_df.copy()
    test['Data_Type'] = 'Statistical_Test'

    # Standardize columns
    common_cols = [
        'Data_Type', 'Group', 'Test_Type', 'Group1', 'Group2',
        'Mean', 'Min', 'Max', 'Q1', 'Median', 'Q3', 'Variance',
        'Statistic', 'p_value', 'Conclusion', 'Mean_Difference', '95%CI'
    ]

    for col in common_cols:
        if col not in desc.columns:
            desc[col] = '-'
        if col not in test.columns:
            test[col] = '-'

    final_df = pd.concat([desc, test], ignore_index=True)
    final_df = final_df[common_cols]

    final_df.to_csv(output_path, encoding='utf-8-sig', index=False)
    print(f"\nAll statistical results saved to: {output_path}")
    return final_df

# ===================== Main =====================
def main():
    df = load_and_check_data(csv_path, file_col, group_col, metric_col)

    desc_stats = calculate_descriptive_stats(df, group_col, metric_col)
    print("\n===== Descriptive Statistics =====")
    print(desc_stats)

    test_results = run_statistical_tests(df, group_col, metric_col)
    print("\n===== Statistical Test Results =====")
    print(test_results)

    final = merge_and_save_results(desc_stats, test_results, stats_output_path)

    print("\n===== Final Result Preview =====")
    print(final.head())

if __name__ == '__main__':
    main()
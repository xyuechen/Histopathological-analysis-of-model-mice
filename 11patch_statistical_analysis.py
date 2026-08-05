import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import chi2_contingency, fisher_exact
from collections import Counter
import warnings
warnings.filterwarnings('ignore')


# Path to sample group CSV
CLP_H5_CSV = r"./h5.csv"

# Folder containing similarity_stats.csv
SIM_CSV_DIR = r"./similarity_plot3"

# Output folder for plots and statistics
OUTPUT_DIR = r"./cluster_distribution_results"

# Plot settings
plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


# Create output directory
os.makedirs(OUTPUT_DIR, exist_ok=True)


df_group = pd.read_csv(CLP_H5_CSV)
print("✅ Successfully loaded sample group file:")
print(df_group.head())


sample_data = []

for idx, row in df_group.iterrows():
    filename = row['filename']
    group = row['group']
    
    # Construct corresponding similarity csv filename
    base = filename.replace(".h5", "")
    sim_csv = f"{base}_similarity_stats.csv"
    sim_path = os.path.join(SIM_CSV_DIR, sim_csv)
    
    if not os.path.exists(sim_path):
        print(f"⚠️ Not found: {sim_csv}")
        continue
    
    # Read cluster IDs
    df_sim = pd.read_csv(sim_path, encoding='utf-8')
    cluster_ids = df_sim['Matched Cluster ID'].values
    
    # Store data
    sample_data.append({
        "sample": base,
        "group": group,
        "cluster_ids": cluster_ids
    })

print(f"\n✅ Loaded cluster data for {len(sample_data)} samples")


group_clusters = {}
group_names = sorted(df_group['group'].unique())

for g in group_names:
    all_clusters = []
    for s in sample_data:
        if s['group'] == g:
            all_clusters.extend(s['cluster_ids'])
    group_clusters[g] = all_clusters


stat_data = []
cluster_labels = sorted({c for g in group_clusters for c in group_clusters[g] if c != -1})

for g in group_names:
    cnt = Counter([c for c in group_clusters[g] if c != -1])
    total = sum(cnt.values())
    row = {'group': g, 'total': total}
    for c in cluster_labels:
        row[f'cluster_{c}'] = cnt.get(c, 0)
    stat_data.append(row)

df_count = pd.DataFrame(stat_data)
print("\n✅ Cluster frequency statistics by group:")
print(df_count)

# Save frequency table
df_count.to_csv(os.path.join(OUTPUT_DIR, "cluster_frequency_distribution_by_group.csv"), index=False, encoding='utf-8-sig')


count_matrix = df_count.iloc[:, 2:].values.T

# Chi-square test
chi2, p_chi2, dof, expected = chi2_contingency(count_matrix)

# Save test results
stats_result = {
    "Test Method": "Chi-square Test",
    "Chi2 Value": round(chi2,4),
    "p-value": round(p_chi2,6),
    "Degrees of Freedom": dof,
    "Conclusion": "Significant difference in cluster distribution between groups" if p_chi2 < 0.05 else "No significant difference in cluster distribution between groups"
}
df_stats = pd.DataFrame([stats_result])
df_stats.to_csv(os.path.join(OUTPUT_DIR, "intergroup_statistical_test_results.csv"), index=False, encoding='utf-8-sig')

print("\n" + "="*60)
print("📊 Intergroup Cluster Distribution Test Results:")
print(f"Chi2 = {chi2:.4f}, p = {p_chi2:.4f}")
print(f"Conclusion: {stats_result['Conclusion']}")
print("="*60)


fig, ax = plt.subplots(figsize=(14, 7))

bar_width = 0.15
x = np.arange(len(cluster_labels))
colors = plt.cm.tab10(np.linspace(0, 1, len(group_names)))

for i, g in enumerate(group_names):
    freqs = [df_count.iloc[i][f'cluster_{c}'] / df_count.iloc[i]['total'] for c in cluster_labels]
    ax.bar(x + i*bar_width, freqs, width=bar_width, label=f'Group {g}', color=colors[i], alpha=0.8)

ax.set_xlabel('Cluster ID', fontsize=12)
ax.set_ylabel('Frequency Ratio', fontsize=12)
ax.set_title(f'Comparison of Matched Cluster ID Distribution Across Groups\np={p_chi2:.4f} ({stats_result["Conclusion"]})', fontsize=14, fontweight='bold')
ax.set_xticks(x + bar_width * (len(group_names)-1)/2)
ax.set_xticklabels(cluster_labels)
ax.legend(fontsize=10)
plt.tight_layout()

# Save plot
plt.savefig(os.path.join(OUTPUT_DIR, "cluster_distribution_histogram_by_group.png"), dpi=300, bbox_inches='tight')
plt.close()

print(f"\n🎉 All tasks completed!")
print(f"📂 Results saved to: {OUTPUT_DIR}")
print(f"📊 Plot: cluster_distribution_histogram_by_group.png")
print(f"📄 Frequency table: cluster_frequency_distribution_by_group.csv")
print(f"📄 Test results: intergroup_statistical_test_results.csv")
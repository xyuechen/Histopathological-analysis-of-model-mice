import torch
import pandas as pd
import umap.umap_ as umap
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import numpy as np
import os
from pathlib import Path
from scipy.spatial.distance import euclidean
from sklearn.metrics.pairwise import cosine_similarity
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.patches import Ellipse
import matplotlib.transforms as transforms


# Original directory (for training fixed UMAP/KMeans)
pt_dir_path = r'./n_avg'
# Paths for three new sample groups
new_pt_dir_path1 = r'./group1'
new_pt_dir_path2 = r'./group2'
new_pt_dir_path3 = r'./group3'
# Output path configuration
csv_output_path = r'./cluster_result.csv'
new_sample_metric_path = r'./new_sample.csv'
pt_output_dir = r'./center'
n_clusters = 5
random_state = 42
feature_dim = 512

plot_output_path = r'./umap_clustering.png'
plot_dpi = 300

new_sample_configs = {
    'Group1': {'path': new_pt_dir_path1, 'color': '#FF6B6B', 'marker': '^', 'size': 90, 'alpha': 0.9},
    'Group2': {'path': new_pt_dir_path2, 'color': '#4ECDC4', 'marker': 's', 'size': 90, 'alpha': 0.9},
    'Group3': {'path': new_pt_dir_path3, 'color': '#FFD166', 'marker': 'D', 'size': 90, 'alpha': 0.9}
}

os.makedirs(pt_output_dir, exist_ok=True)
os.makedirs(os.path.dirname(plot_output_path), exist_ok=True)


def load_all_pt_files(pt_dir, feature_dim=1024):
    all_features = []
    all_sample_names = []
    pt_files = [f for f in os.listdir(pt_dir) if f.endswith('.pt')]
    if not pt_files:
        raise FileNotFoundError(f"No .pt files found in: {pt_dir}")
    for pt_file in pt_files:
        file_path = os.path.join(pt_dir, pt_file)
        try:
            features_tensor = torch.load(file_path)
            if len(features_tensor.shape) == 1:
                if features_tensor.shape[0] != feature_dim:
                    print(f"Skipping {pt_file}: dimension mismatch")
                    continue
                features = features_tensor.unsqueeze(0).numpy()
                file_sample_names = [Path(pt_file).stem]
            elif len(features_tensor.shape) == 2:
                if features_tensor.shape[1] != feature_dim:
                    print(f"Skipping {pt_file}: dimension mismatch")
                    continue
                features = features_tensor.numpy()
                file_sample_names = [f"{Path(pt_file).stem}_Sample_{i}" for i in range(features.shape[0])]
            else:
                print(f"Skipping {pt_file}: invalid dimensions")
                continue
            all_features.append(features)
            all_sample_names.extend(file_sample_names)
        except Exception as e:
            print(f"Failed to read {pt_file}: {e}")
    if not all_features:
        raise ValueError("No valid features loaded")
    return np.concatenate(all_features, axis=0), all_sample_names

def calculate_metrics(sample_feature, cluster_centers):
    metrics = {}
    for idx, center in enumerate(cluster_centers):
        eu_dist = euclidean(sample_feature, center)
        cos_sim = cosine_similarity(sample_feature.reshape(1, -1), center.reshape(1, -1))[0][0]
        metrics[f'Cluster_{idx}_Euclidean_Distance'] = eu_dist
        metrics[f'Cluster_{idx}_Cosine_Similarity'] = cos_sim
    dist_list = [metrics[f'Cluster_{i}_Euclidean_Distance'] for i in range(len(cluster_centers))]
    sim_list = [metrics[f'Cluster_{i}_Cosine_Similarity'] for i in range(len(cluster_centers))]
    metrics['Best_Match_Cluster_By_Distance'] = np.argmin(dist_list)
    metrics['Best_Match_Cluster_By_Similarity'] = np.argmax(sim_list)
    return metrics

def confidence_ellipse(x, y, ax, n_std=2.0, facecolor='none', edgecolor='gray', linestyle='--', linewidth=1.5):
    if x.size == 0 or y.size == 0:
        return
    cov = np.cov(x, y)
    pearson = cov[0, 1]/np.sqrt(cov[0,0]*cov[1,1])
    ell_radius_x = np.sqrt(1 + pearson)
    ell_radius_y = np.sqrt(1 - pearson)
    ellipse = Ellipse((0,0), width=ell_radius_x*2, height=ell_radius_y*2,
                      facecolor=facecolor, edgecolor=edgecolor, linestyle=linestyle, linewidth=linewidth)
    scale_x = np.sqrt(cov[0,0])*n_std
    scale_y = np.sqrt(cov[1,1])*n_std
    mean_x = np.mean(x)
    mean_y = np.mean(y)
    transf = transforms.Affine2D().rotate_deg(45).scale(scale_x, scale_y).translate(mean_x, mean_y)
    ellipse.set_transform(transf + ax.transData)
    return ax.add_patch(ellipse)


def plot_umap_clusters_enhanced(
    original_embedding, original_clusters,
    new_samples_embeddings, new_samples_clusters,
    cluster_centers_2d, cluster_centers_1024d,
    new_sample_configs, group_avg_distances,
    save_path, dpi=300, n_clusters=5
):
    plt.style.use('default')
    palette = sns.color_palette('husl', n_colors=n_clusters)
    fig, ax = plt.subplots(figsize=(15,12))


    for cid in range(n_clusters):
        mask = original_clusters == cid
        x, y = original_embedding[mask,0], original_embedding[mask,1]
        if len(x)>0:
            ax.scatter(x,y,c=[palette[cid]], marker='o', s=50, alpha=0.6,
                      edgecolors='black', linewidths=0.5)
        if len(x)>3:
            confidence_ellipse(x,y,ax, edgecolor=palette[cid], linestyle='--', linewidth=2)


    for name, cfg in new_sample_configs.items():
        emb = new_samples_embeddings[name]
        avg_d = group_avg_distances[name]
        label = f'{name} | Avg Dist = {avg_d:.2f}'
        ax.scatter(emb[:,0], emb[:,1], label=label,
                  c=cfg['color'], marker=cfg['marker'],
                  s=cfg['size'], alpha=cfg['alpha'],
                  edgecolors='black', linewidth=1, zorder=5)


    ax.scatter(cluster_centers_2d[:,0], cluster_centers_2d[:,1],
              label='Original Cluster Centers',
              c='black', marker='*', s=300,
              edgecolors='white', linewidths=2, zorder=8)

    ax.set_title(f'UMAP Clustering (n_clusters={n_clusters})', fontsize=18, pad=20)
    ax.set_xlabel('UMAP 1', fontsize=14)
    ax.set_ylabel('UMAP 2', fontsize=14)
    ax.grid(True, alpha=0.3)
    ax.legend(loc='best', fontsize=11, framealpha=0.9, shadow=True, ncol=2)
    plt.tight_layout()
    plt.savefig(save_path, dpi=dpi, bbox_inches='tight')
    plt.close()
    print(f"\nUMAP plot saved to: {save_path}")


original_features, original_names = load_all_pt_files(pt_dir_path, feature_dim)
scaler = StandardScaler()
original_scaled = scaler.fit_transform(original_features)

reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, n_components=2, random_state=random_state)
original_emb = reducer.fit_transform(original_scaled)

kmeans = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
original_clusters = kmeans.fit_predict(original_emb)
centers_2d = kmeans.cluster_centers_

centers_1024d = []
for c in range(n_clusters):
    feats = original_features[original_clusters == c]
    centers_1024d.append(np.mean(feats, axis=0) if len(feats)>0 else np.zeros(feature_dim))
centers_1024d = np.array(centers_1024d)


pd.DataFrame({
    'Sample_Name': original_names,
    'Cluster_ID': original_clusters,
    'UMAP_X': original_emb[:,0],
    'UMAP_Y': original_emb[:,1]
}).to_csv(csv_output_path, index=False, encoding='utf-8')

new_emb, new_clust, new_feat, new_names = {},{},{},{}
all_metrics = []
group_avg_dist = {}

for name, cfg in new_sample_configs.items():
    feats, names = load_all_pt_files(cfg['path'], feature_dim)
    scaled = scaler.transform(feats)
    emb = reducer.transform(scaled)
    clust = kmeans.predict(emb)

    new_feat[name] = feats
    new_emb[name] = emb
    new_clust[name] = clust
    new_names[name] = names

 
    dists = []
    for f, c in zip(feats, clust):
        d = euclidean(f, centers_1024d[c])
        dists.append(d)
    group_avg_dist[name] = np.mean(dists)


    for i, n in enumerate(names):
        m = calculate_metrics(feats[i], centers_1024d)
        m.update({'Sample_Name':f'{name}_{n}','Group':name,'Cluster':clust[i],'UMAP_X':emb[i,0],'UMAP_Y':emb[i,1]})
        all_metrics.append(m)

metrics_df = pd.DataFrame(all_metrics)
cols = ['Sample_Name','Group','Cluster','UMAP_X','UMAP_Y'] + [c for c in metrics_df if c not in ['Sample_Name','Group','Cluster','UMAP_X','UMAP_Y']]
metrics_df = metrics_df[cols]
metrics_df.to_csv(new_sample_metric_path, index=False, encoding='utf-8')


plot_umap_clusters_enhanced(
    original_embedding=original_emb,
    original_clusters=original_clusters,
    new_samples_embeddings=new_emb,
    new_samples_clusters=new_clust,
    cluster_centers_2d=centers_2d,
    cluster_centers_1024d=centers_1024d,
    new_sample_configs=new_sample_configs,
    group_avg_distances=group_avg_dist,
    save_path=plot_output_path,
    dpi=plot_dpi,
    n_clusters=n_clusters
)


print("\n=== Completed ===")
print(f"Original samples: {len(original_names)}")
for g in new_sample_configs:
    print(f"{g}: {len(new_names[g])} samples | Average distance: {group_avg_dist[g]:.2f}")
print(f"UMAP plot: {plot_output_path}")
import os
import torch
import numpy as np
import h5py
import matplotlib.pyplot as plt
import csv
from tqdm import tqdm
from collections import defaultdict, Counter
from sklearn.metrics.pairwise import cosine_similarity
from PIL import Image
Image.MAX_IMAGE_PIXELS = 2300000000000000000


CLUSTER_CENTER_PATH = r"./cluster_results/cluster_centers_24x1024.pt"
H5_DIR = r"./h5"
OUTPUT_DIR = r"./similarity_plot"
sim_hold = 0.3
plot_dpi = 300
alpha = 0.7
EXPECTED_FEATURE_DIM = 1024
SUPPORTED_SPACING = [256, 512]
SPACING_TOLERANCE = 10
SAMPLE_SIZE = 200
SHOW_OUTLIERS = False


os.makedirs(OUTPUT_DIR, exist_ok=True)
plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def load_cluster_centers(pt_path, expected_feature_dim=1024):
    try:
        centers_tensor = torch.load(pt_path, map_location="cpu")
        centers_np = centers_tensor.numpy().astype(np.float32)
        
        if len(centers_np.shape) != 2:
            raise ValueError(f"Invalid cluster center dimensions! Expected 2D array, got {len(centers_np.shape)}D")
        if centers_np.shape[1] != expected_feature_dim:
            raise ValueError(f"Feature dimension mismatch! Expected {expected_feature_dim}, got {centers_np.shape[1]}")
        
        n_clusters = centers_np.shape[0]
        print(f" Successfully loaded cluster centers: {centers_np.shape}")
        print(f"   Number of clusters: {n_clusters}, Feature dimension: {centers_np.shape[1]}")
        
        return centers_np, n_clusters
    except Exception as e:
        raise RuntimeError(f"Failed to load cluster centers: {e}")

def detect_coords_spacing_by_neighbor(coords):

    if len(coords) > SAMPLE_SIZE:
        sample_coords = coords[:SAMPLE_SIZE].copy()
    else:
        sample_coords = coords.copy()
    
    neighbor_distances = []
    for i in range(len(sample_coords)):
        dists = np.linalg.norm(sample_coords - sample_coords[i], axis=1)
        min_dist = dists[dists > 0].min() if len(dists[dists > 0]) > 0 else 0
        if min_dist > 0:
            neighbor_distances.append(min_dist)
    
    if not neighbor_distances:
        return None
    
    distance_counter = Counter()
    for dist in neighbor_distances:
        for target_spacing in SUPPORTED_SPACING:
            if abs(dist - target_spacing) <= SPACING_TOLERANCE:
                distance_counter[target_spacing] += 1
                break
    
    if distance_counter:
        detected_spacing = max(distance_counter.items(), key=lambda x: x[1])[0]
        confidence = distance_counter[detected_spacing] / len(neighbor_distances)
        if confidence >= 0.3:
            return detected_spacing
    
    return None

def load_h5_file(h5_path, expected_feature_dim=1024):
    try:
        with h5py.File(h5_path, "r") as f:
            if "coords" not in f or "features" not in f:
                raise ValueError("Missing 'coords' or 'features' key")
            
            coords = np.array(f["coords"], dtype=np.float32)
            features = np.array(f["features"], dtype=np.float32)
            
            if len(coords.shape) != 2 or coords.shape[1] != 2:
                raise ValueError(f"Invalid coords shape! Expected (N,2), got {coords.shape}")
            if len(features.shape) != 2 or features.shape[1] != expected_feature_dim:
                raise ValueError(f"Invalid features shape! Expected (N,{expected_feature_dim}), got {features.shape}")
            if coords.shape[0] != features.shape[0]:
                raise ValueError(f"Count mismatch! coords:{coords.shape[0]}, features:{features.shape[0]}")
        
        spacing = detect_coords_spacing_by_neighbor(coords)
        if spacing is None:
            print(f" Warning {h5_path}: Valid spacing not detected ({SUPPORTED_SPACING}), using raw coordinates")
        
        return coords, features, spacing
    except Exception as e:
        print(f" Failed to load H5 file {h5_path}: {e}")
        return None, None, None

def calculate_cosine_similarity(features, cluster_centers):
    features = features / (np.linalg.norm(features, axis=1, keepdims=True) + 1e-8)
    cluster_centers = cluster_centers / (np.linalg.norm(cluster_centers, axis=1, keepdims=True) + 1e-8)
    
    similarity_matrix = cosine_similarity(features, cluster_centers)
    max_sim = np.max(similarity_matrix, axis=1)
    max_cluster = np.argmax(similarity_matrix, axis=1)
    max_cluster[max_sim < sim_hold] = -1
    
    return max_sim, max_cluster, similarity_matrix

def save_similarity_csv(h5_filename, coords, max_cluster, max_sim, similarity_matrix, output_dir):
    csv_filename = f"{os.path.splitext(h5_filename)[0]}_similarity_stats.csv"
    csv_path = os.path.join(output_dir, csv_filename)
    
    header = ["Point Index", "X Coord", "Y Coord", "Matched Cluster ID", "Max Cosine Similarity"]
    for i in range(similarity_matrix.shape[1]):
        header.append(f"Cluster {i} Cosine Similarity")
    
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for idx in range(len(coords)):
            row = [
                idx,
                round(coords[idx][0], 2),
                round(coords[idx][1], 2),
                int(max_cluster[idx]),
                round(max_sim[idx], 6)
            ]
            row.extend([round(s, 6) for s in similarity_matrix[idx]])
            writer.writerow(row)
    
    print(f" CSV stats saved: {csv_path}")
    return csv_path

def plot_spatial_distribution(coords, spacing, max_cluster, h5_filename, output_dir, n_clusters, sim_hold):
    plot_coords = coords.copy()
    if spacing is not None:
        plot_coords = plot_coords / spacing
        print(f" {h5_filename}: Detected spacing={spacing}, coordinates normalized (/={spacing})")
    
    x_vals = plot_coords[:, 0]
    y_vals = plot_coords[:, 1]
    
    xmax = max(x_vals) + 10 if len(x_vals) > 0 else 10
    ymax = max(y_vals) + 10 if len(y_vals) > 0 else 10
    
    fig_width = max(xmax / 20, 5)
    fig_height = max(ymax / 20, 5)
    point_size = max((xmax + ymax) / 80, 1)
    
    fig, ax = plt.subplots(figsize=(fig_width, fig_height))
    color_map = plt.cm.get_cmap("tab20c", n_clusters)
    
    outlier_mask = max_cluster == -1
    if SHOW_OUTLIERS and np.sum(outlier_mask) > 0:
        ax.scatter(
            plot_coords[outlier_mask, 0], plot_coords[outlier_mask, 1],
            c="black", s=point_size, alpha=alpha, label="Outlier",
            edgecolors="none"
        )
    
    cluster_ids = sorted(set(max_cluster) - {-1})
    for cluster_id in cluster_ids:
        cluster_mask = max_cluster == cluster_id
        ax.scatter(
            plot_coords[cluster_mask, 0], plot_coords[cluster_mask, 1],
            c=[color_map(cluster_id)], s=point_size, alpha=alpha,
            label=f"Cluster {cluster_id}", edgecolors="none"
        )
    
    spacing_note = f", spacing={spacing} (normalized)" if spacing else ", raw coordinates"
    outlier_note = " (show outliers)" if SHOW_OUTLIERS else " (hide outliers)"
    ax.set_title(
        f"{h5_filename} Spatial Distribution (clusters={n_clusters}, sim threshold={sim_hold}{spacing_note}{outlier_note})",
        fontsize=14, fontweight="bold"
    )
    ax.set_xlabel("X Coord (normalized)" if spacing else "X Coord", fontsize=12)
    ax.set_ylabel("Y Coord (normalized)" if spacing else "Y Coord", fontsize=12)
    ax.grid(alpha=0.3, linestyle="--")
    
    handles, labels = ax.get_legend_handles_labels()
    if len(labels) > 21:
        handles = handles[:20] + [handles[-1]]
        labels = labels[:20] + [labels[-1]]
    ax.legend(handles, labels, bbox_to_anchor=(1.05, 1), loc="upper left", fontsize=8)
    plt.gca().invert_yaxis()
    
    output_path = os.path.join(output_dir, f"{os.path.splitext(h5_filename)[0]}_spatial_plot.png")
    plt.tight_layout()
    plt.savefig(output_path, dpi=plot_dpi, bbox_inches="tight")
    plt.close()
    
    total_points = len(max_cluster)
    outlier_count = np.sum(outlier_mask)
    cluster_count = defaultdict(int)
    for c in max_cluster:
        if c != -1:
            cluster_count[c] += 1
    
    print(f" {h5_filename} stats:")
    print(f"   Total points: {total_points}")
    print(f"   Outlier points: {outlier_count} ({outlier_count/total_points*100:.2f}%)")
    print(f"   Matched clusters: {len(cluster_count)}")
    print(f"   Dominant cluster: {max(cluster_count.items(), key=lambda x: x[1]) if cluster_count else 'None'}")
    print(f"   Figure size: {fig_width:.1f}x{fig_height:.1f} in, point size: {point_size:.1f}")
    print(f"   Plot saved: {output_path}\n")

def process_all_h5_files(h5_dir, cluster_centers, n_clusters, sim_hold, expected_feature_dim=1024):
    h5_files = [f for f in os.listdir(h5_dir) if f.endswith(".h5")]
    if not h5_files:
        raise FileNotFoundError(f"No H5 files found in directory: {h5_dir}")
    
    print(f"\n Processing H5 files ({len(h5_files)} total), clusters={n_clusters}, sim threshold={sim_hold}")
    print(f" Outlier display: {'ON' if SHOW_OUTLIERS else 'OFF'}")
    
    for h5_filename in tqdm(h5_files, desc="Processing H5 files"):
        h5_path = os.path.join(h5_dir, h5_filename)
        coords, features, spacing = load_h5_file(h5_path, expected_feature_dim)
        if coords is None or features is None:
            continue
        
        max_sim, max_cluster, similarity_matrix = calculate_cosine_similarity(features, cluster_centers)
        plot_spatial_distribution(coords, spacing, max_cluster, h5_filename, OUTPUT_DIR, n_clusters, sim_hold)
        save_similarity_csv(h5_filename, coords, max_cluster, max_sim, similarity_matrix, OUTPUT_DIR)


if __name__ == "__main__":
    try:
        cluster_centers, n_clusters = load_cluster_centers(CLUSTER_CENTER_PATH, EXPECTED_FEATURE_DIM)
        process_all_h5_files(H5_DIR, cluster_centers, n_clusters, sim_hold, EXPECTED_FEATURE_DIM)
        print(f"\n All files processed! Results saved to: {OUTPUT_DIR}")
        print(f" Each H5 file outputs: spatial plot (.png) + similarity stats (.csv)")
    except Exception as e:
        print(f"\n Program failed: {e}")
        raise
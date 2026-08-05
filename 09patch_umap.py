import os
import sys
import h5py
import faiss
import torch
import random
import umap
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm
from collections import defaultdict


force_cpu = True
H5_DIR = r"./h5"
CSV_GROUP_PATH = r"./h5.csv"
OUTPUT_DIR = r"./cluster_results"
n_pick = 2000
n_clusters = 24
n_q = 50
random_seed = 42
Cluster_density = 100000.0

UMAP_N_NEIGHBORS = 15
UMAP_MIN_DIST = 0.1
UMAP_N_COMPONENTS = 2
UMAP_METRIC = "cosine"


random.seed(random_seed)
np.random.seed(random_seed)

os.makedirs(OUTPUT_DIR, exist_ok=True)

use_gpu = False
print(f"GPU availability: {use_gpu}")
print("Running K-means in CPU mode with optimized memory usage")
print(f"Cluster density threshold: {Cluster_density} (points below this will be filtered)")
print(f"UMAP params: n_neighbors={UMAP_N_NEIGHBORS}, min_dist={UMAP_MIN_DIST}, metric={UMAP_METRIC}")


def read_h5_files(h5_dir):
    h5_data = {}
    h5_files = [f for f in os.listdir(h5_dir) if f.endswith(".h5")]

    if not h5_files:
        raise FileNotFoundError(f"No H5 files found in directory: {h5_dir}")

    for h5_file in tqdm(h5_files, desc="Reading H5 files"):
        file_path = os.path.join(h5_dir, h5_file)
        try:
            with h5py.File(file_path, "r") as f:
                if "coords" not in f or "features" not in f:
                    print(f"Warning: File {h5_file} missing coords or features, skipped")
                    continue

                coords_shape = f["coords"].shape
                features_shape = f["features"].shape

                if len(features_shape) != 2 or features_shape[1] != 1024:
                    print(f"Warning: Features in {h5_file} are not 1024-dimensional, skipped")
                    continue
                if len(coords_shape) != 2 or coords_shape[1] != 2:
                    print(f"Warning: Coords in {h5_file} are not 2D, skipped")
                    continue
                if coords_shape[0] != features_shape[0]:
                    print(f"Warning: Mismatch between coords and features count in {h5_file}, skipped")
                    continue

                h5_data[h5_file] = file_path
        except Exception as e:
            print(f"Error reading {h5_file}: {e}, skipped")

    if not h5_data:
        raise ValueError("No valid H5 files loaded successfully")

    return h5_data

def read_group_csv(csv_path):
    try:
        df = pd.read_csv(csv_path, header=None, usecols=[0, 1])
        if df.shape[1] < 2:
            raise ValueError("CSV requires at least two columns (H5 filename, group)")

        df = df.dropna()
        df[0] = df[0].astype(str).str.strip()
        df[1] = df[1].astype(str).str.strip()

        group_map = dict(zip(df[0], df[1]))

        print("\n=== CSV Group Mapping Preview (First 10 Entries) ===")
        for i, (h5_name, group) in enumerate(group_map.items()):
            if i >= 10:
                break
            print(f"  H5 file: {h5_name} → Group: {group}")

        group_count = pd.Series(list(group_map.values())).value_counts()
        print("\n=== Group Distribution ===")
        print(group_count)

        return group_map
    except Exception as e:
        raise RuntimeError(f"Failed to read group CSV: {e}")


def sample_and_concat_features(h5_data, n_pick):
    group_map = read_group_csv(CSV_GROUP_PATH)

    all_features = []
    meta_info = []
    coords_dict = {}
    total_samples = 0

    for h5_name, file_path in tqdm(h5_data.items(), desc="Sampling features"):
        with h5py.File(file_path, "r") as f:
            coords = np.array(f["coords"], dtype=np.float32)
            features = np.array(f["features"], dtype=np.float32)

        coords_dict[h5_name] = coords
        current_group = group_map.get(h5_name, "Unknown")
        if current_group == "Unknown":
            print(f"Warning: No group found for {h5_name}, marked as 'Unknown'")

        n_samples = min(n_pick, len(features))
        sample_indices = random.sample(range(len(features)), n_samples)

        sampled_features = features[sample_indices].astype(np.float32)
        all_features.append(sampled_features)
        total_samples += n_samples

        for idx in sample_indices:
            meta_info.append((h5_name, idx, current_group))

        del features, coords

    try:
        all_features = np.vstack(all_features)
    except MemoryError:
        raise MemoryError(f"Out of memory! Sampling {total_samples} features. Reduce n_pick (current={n_pick})")

    print(f"\n=== Sampling Summary ===")
    print(f"  Valid H5 files: {len(h5_data)}")
    print(f"  Total sampled features: {all_features.shape[0]}")
    print(f"  Memory usage: {all_features.nbytes/1024/1024:.2f} MB")

    meta_group = [g for _, _, g in meta_info]
    meta_group_count = pd.Series(meta_group).value_counts()
    print("\n=== Group Distribution After Sampling ===")
    print(meta_group_count)

    return all_features, meta_info, coords_dict


def umap_dim_reduction(features, random_seed=42):
    print("\n=== Starting UMAP Dimensionality Reduction (1024D → 2D) ===")
    print(f"  Input shape: {features.shape}")
    print(f"  UMAP params: n_neighbors={UMAP_N_NEIGHBORS}, min_dist={UMAP_MIN_DIST}, metric={UMAP_METRIC}")

    umap_model = umap.UMAP(
        n_neighbors=UMAP_N_NEIGHBORS,
        min_dist=UMAP_MIN_DIST,
        n_components=UMAP_N_COMPONENTS,
        metric=UMAP_METRIC,
        random_state=random_seed,
        verbose=True
    )

    umap_embeddings = umap_model.fit_transform(features)

    print(f"  UMAP completed, output shape: {umap_embeddings.shape}")
    print(f"  UMAP range: X∈[{umap_embeddings[:,0].min():.2f}, {umap_embeddings[:,0].max():.2f}], Y∈[{umap_embeddings[:,1].min():.2f}, {umap_embeddings[:,1].max():.2f}]")

    umap_embedding_path = os.path.join(OUTPUT_DIR, "umap_embeddings.npy")
    np.save(umap_embedding_path, umap_embeddings)
    print(f"  UMAP embeddings saved to: {umap_embedding_path}")

    return umap_embeddings


def calculate_cluster_density(labels, distances, centers, features):
    print("\n=== Calculating Cluster Density and Filtering Invalid Points ===")

    filtered_labels = labels.copy()
    filtered_distances = distances.copy()
    filtered_features = features.copy()
    density_stats = []

    for cluster_id in range(n_clusters):
        cluster_mask = (labels == cluster_id)
        cluster_distances = distances[cluster_mask]
        cluster_features = features[cluster_mask]

        if len(cluster_distances) == 0:
            density_stats.append({
                "Cluster ID": cluster_id,
                "Original points": 0,
                "Total distance": 0,
                "Avg density": 0,
                "Points after filter": 0,
                "Filtered out": 0
            })
            continue

        total_distance = np.sum(cluster_distances)
        avg_density = total_distance / len(cluster_distances)

        valid_mask = cluster_distances <= Cluster_density
        invalid_count = len(cluster_distances) - np.sum(valid_mask)

        cluster_indices = np.where(cluster_mask)[0]
        invalid_indices = cluster_indices[~valid_mask]
        filtered_labels[invalid_indices] = -1

        density_stats.append({
            "Cluster ID": cluster_id,
            "Original points": len(cluster_distances),
            "Total distance": round(total_distance, 6),
            "Avg density": round(avg_density, 6),
            "Points after filter": int(np.sum(valid_mask)),
            "Filtered out": int(invalid_count)
        })

    density_df = pd.DataFrame(density_stats)
    density_path = os.path.join(OUTPUT_DIR, "cluster_density_stats.csv")
    density_df.to_csv(density_path, index=False, encoding="utf-8-sig")

    print("\n=== Cluster Density Statistics ===")
    print(density_df)

    total_original = len(labels)
    total_filtered = np.sum(filtered_labels != -1)
    total_invalid = np.sum(filtered_labels == -1)

    print("\n=== Global Filtering Summary ===")
    print(f"  Original total points: {total_original}")
    print(f"  Valid points after filtering: {total_filtered}")
    print(f"  Invalid points removed: {total_invalid}")
    print(f"  Filter ratio: {total_invalid/total_original*100:.2f}%")

    valid_global_mask = (filtered_labels != -1)
    filtered_features = filtered_features[valid_global_mask]
    filtered_distances = filtered_distances[valid_global_mask]
    filtered_labels = filtered_labels[valid_global_mask]

    return filtered_labels, filtered_distances, filtered_features, density_df


def faiss_kmeans(features, n_clusters, use_gpu, random_seed=42):
    mean = np.mean(features, axis=0, keepdims=True)
    std = np.std(features, axis=0, keepdims=True) + 1e-8
    features -= mean
    features /= std

    kmeans = faiss.Kmeans(
        d=features.shape[1],
        k=n_clusters,
        niter=50,
        nredo=2,
        verbose=True,
        seed=random_seed,
        gpu=use_gpu,
        max_points_per_centroid=1000,
        min_points_per_centroid=10
    )

    print("\n=== Starting K-means Clustering ===")
    kmeans.train(features)

    distances, labels = kmeans.index.search(features, 1)
    labels = labels.reshape(-1)
    distances = distances.reshape(-1)
    centers = kmeans.centroids

    filtered_labels, filtered_distances, filtered_features, density_df = calculate_cluster_density(
        labels, distances, centers, features
    )

    cluster_count = pd.Series(filtered_labels).value_counts().sort_index()
    print("\n=== Filtered Cluster Size Distribution ===")
    print(cluster_count)

    return filtered_labels, centers, filtered_distances, filtered_features, density_df


def plot_umap_clusters(meta_info, labels, umap_embeddings, output_path, density_df):
    plt.figure(figsize=(15, 10))
    cluster_umap_coords = defaultdict(list)

    valid_umap_embeddings = []
    valid_labels = []
    for i, label in enumerate(labels):
        if label != -1:
            valid_umap_embeddings.append(umap_embeddings[i])
            valid_labels.append(label)
    valid_umap_embeddings = np.array(valid_umap_embeddings)

    for i, cluster_id in enumerate(valid_labels):
        cluster_umap_coords[cluster_id].append(valid_umap_embeddings[i])

    n_valid_clusters = len(cluster_umap_coords)
    colors = plt.cm.get_cmap("tab20c" if n_valid_clusters>20 else "tab20", n_valid_clusters)

    cluster_ids = sorted(cluster_umap_coords.keys())
    for i, cluster_id in enumerate(cluster_ids):
        coords = np.array(cluster_umap_coords[cluster_id])
        plt.scatter(
            coords[:, 0], coords[:, 1],
            c=colors(i),
            alpha=0.6, s=4,
            edgecolors="none"
        )

    plt.title(f"UMAP + K-means Clustering (n_clusters={n_clusters}, Density Threshold={Cluster_density})\nUMAP params: n_neighbors={UMAP_N_NEIGHBORS}, min_dist={UMAP_MIN_DIST}, metric={UMAP_METRIC}",
              fontsize=14, fontweight="bold")
    plt.xlabel("UMAP Dimension 1", fontsize=12)
    plt.ylabel("UMAP Dimension 2", fontsize=12)
    plt.grid(alpha=0.2, linestyle="--")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"\nUMAP cluster plot saved to: {output_path}")

def calculate_group_ratio(meta_info, labels, n_clusters, output_path):
    print("\n=== Calculating Group Ratio per Cluster (Valid Points Only) ===")

    valid_meta = []
    valid_labels = []
    for i, label in enumerate(labels):
        if label != -1:
            valid_meta.append(meta_info[i])
            valid_labels.append(label)

    cluster_group_data = defaultdict(list)
    for i, (_, _, group) in enumerate(valid_meta):
        cluster_id = valid_labels[i]
        cluster_group_data[cluster_id].append(group)

    result_rows = []
    all_unique_groups = sorted(set([g for _, _, g in meta_info]))

    for cluster_id in range(n_clusters):
        group_list = cluster_group_data.get(cluster_id, [])
        total_points = len(group_list)

        row = {
            "Cluster ID": cluster_id,
            "Valid points": total_points,
            "Invalid points": len([l for l in labels if l == cluster_id]) - total_points
        }

        if total_points > 0:
            group_count = pd.Series(group_list).value_counts()
            for group in all_unique_groups:
                count = group_count.get(group, 0)
                ratio = (count / total_points) * 100
                row[f"Group_{group}_Count"] = count
                row[f"Group_{group}_Ratio(%)"] = round(ratio, 2)
            if "Unknown" not in all_unique_groups and "Unknown" in group_count:
                count = group_count.get("Unknown", 0)
                ratio = (count / total_points) * 100
                row["Group_Unknown_Count"] = count
                row["Group_Unknown_Ratio(%)"] = round(ratio, 2)
        else:
            for group in all_unique_groups:
                row[f"Group_{group}_Count"] = 0
                row[f"Group_{group}_Ratio(%)"] = 0.0
            row["Group_Unknown_Count"] = 0
            row["Group_Unknown_Ratio(%)"] = 0.0

        result_rows.append(row)

    df_result = pd.DataFrame(result_rows)
    base_cols = ["Cluster ID", "Valid points", "Invalid points"]
    group_cols = [col for col in df_result.columns if col not in base_cols]
    df_result = df_result[base_cols + sorted(group_cols)]

    df_result.to_csv(output_path, index=False, encoding="utf-8-sig")

    print("\n=== Group Ratio Calculation Completed ===")
    print(f"  Results saved to: {output_path}")
    print(f"  Clusters covered: {len(result_rows)}")
    print(f"  Groups involved: {len(all_unique_groups)}")

    print("\n=== Preview of First 5 Clusters ===")
    print(df_result.head())

def get_top_nq_points(meta_info, labels, distances, coords_dict, n_q, output_path):
    valid_meta = []
    valid_labels = []
    valid_distances = []
    for i, label in enumerate(labels):
        if label != -1:
            valid_meta.append(meta_info[i])
            valid_labels.append(label)
            valid_distances.append(distances[i])

    cluster_points = defaultdict(list)

    for i, (h5_name, idx, group) in enumerate(valid_meta):
        cluster_id = valid_labels[i]
        distance = valid_distances[i]
        coord = coords_dict[h5_name][idx]

        cluster_points[cluster_id].append({
            "h5_name": h5_name,
            "original_index": idx,
            "group": group,
            "distance": distance,
            "coord_x": coord[0],
            "coord_y": coord[1]
        })

    top_points = []
    for cluster_id in range(n_clusters):
        points = cluster_points[cluster_id]
        if not points:
            continue

        points_sorted = sorted(points, key=lambda x: x["distance"])
        top_n = points_sorted[:n_q]

        for rank, point in enumerate(top_n, 1):
            top_points.append({
                "Cluster ID": cluster_id,
                "Rank (by distance ascending)": rank,
                "H5 filename": point["h5_name"],
                "Original index in H5": point["original_index"],
                "Group": point["group"],
                "Distance to center": round(point["distance"], 6),
                "Coord X": round(point["coord_x"], 6),
                "Coord Y": round(point["coord_y"], 6)
            })

    df_top = pd.DataFrame(top_points)
    df_top.to_csv(output_path, index=False, encoding="utf-8-sig")

    print("\n=== Top Central Points Extraction Completed ===")
    print(f"  File saved to: {output_path}")
    print(f"  Valid points extracted: {len(top_points)}")


if __name__ == "__main__":
    try:
        h5_data = read_h5_files(H5_DIR)
        all_features, meta_info, coords_dict = sample_and_concat_features(h5_data, n_pick)
        umap_embeddings = umap_dim_reduction(all_features, random_seed)
        labels, centers, distances, filtered_features, density_df = faiss_kmeans(
            all_features, n_clusters, use_gpu, random_seed
        )

        centers_tensor = torch.tensor(centers, dtype=torch.float32)
        centers_path = os.path.join(OUTPUT_DIR, f"cluster_centers_{n_clusters}x1024.pt")
        torch.save(centers_tensor, centers_path)
        print(f"\nCluster centers saved to: {centers_path} (shape: {centers_tensor.shape})")

        density_path = os.path.join(OUTPUT_DIR, "cluster_density_stats.csv")
        density_df.to_csv(density_path, index=False, encoding="utf-8-sig")
        print(f"Cluster density stats saved to: {density_path}")

        umap_plot_path = os.path.join(OUTPUT_DIR, "umap_cluster_scatter_plot.png")
        plot_umap_clusters(meta_info, labels, umap_embeddings, umap_plot_path, density_df)

        ratio_path = os.path.join(OUTPUT_DIR, "cluster_group_ratio.csv")
        calculate_group_ratio(meta_info, labels, n_clusters, ratio_path)

        top_points_path = os.path.join(OUTPUT_DIR, f"cluster_top{n_q}_points.csv")
        get_top_nq_points(meta_info, labels, distances, coords_dict, n_q, top_points_path)

        print("\n========================")
        print("All tasks completed successfully!")
        print(f"Results directory: {OUTPUT_DIR}")
        print(f"Density threshold: {Cluster_density}")
        print(f"Invalid points filtered out: {len(all_features) - len(filtered_features)}")
        print(f"Key outputs: UMAP plot, UMAP embeddings, cluster centers, group ratios")
        print("========================")

    except ImportError as e:
        if "umap" in str(e):
            print("\n❌ Error: UMAP library not installed! Please install:")
            print("  pip install umap-learn")
        else:
            print(f"\n❌ Import error: {e}")
        sys.exit(1)
    except MemoryError as e:
        print(f"\n❌ Error: Out of memory! {e}")
        print("Suggestions:")
        print("  1. Reduce n_pick (e.g., from 1000 → 500)")
        print("  2. Close other memory-heavy programs")
        print("  3. Increase virtual memory")
        print("  4. Lower UMAP n_neighbors")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ Runtime error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
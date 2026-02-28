#!/usr/bin/env python3
"""Single-session CEBRA — linearized U-maze coordinate decoding.

Trains a single-session CEBRA model on one mouse, evaluates with both
KNN and Ridge decoders using a 90/10 temporal train/test split.
Positions are linearized along the U-maze centerline (linear_progress,
lateral_distance).

Usage:
    python cebra_single_linear.py \
        --mouse M1199_PAG \
        --data-dir /path/to/dataset
"""

import argparse
import csv
import json
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")  # headless backend — must be set before pyplot import

import cebra
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import umap
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.neighbors import KNeighborsRegressor


# ── Logging ──────────────────────────────────────────────────────────────────

def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ── Maze geometry and linearization ──────────────────────────────────────────

MAZE_CENTERLINE = np.array([
    [0.175, 0.0],     # bottom of left arm (shock zone)
    [0.175, 0.875],   # top of left arm
    [0.825, 0.875],   # top of right arm
    [0.825, 0.0],     # bottom of right arm (safe zone)
])

_NB_BINS_PER_UNIT = 500

_segments = np.diff(MAZE_CENTERLINE, axis=0)
_seg_lengths = np.linalg.norm(_segments, axis=1)
_cumulative_length = np.concatenate([[0], np.cumsum(_seg_lengths)])
_total_length = _cumulative_length[-1]

_maze_points_list = []
_linear_values_list = []
for _i in range(len(_seg_lengths)):
    _n_pts = max(int(_seg_lengths[_i] * _NB_BINS_PER_UNIT), 2)
    _include_end = (_i == len(_seg_lengths) - 1)
    _t = np.linspace(0, 1, _n_pts, endpoint=_include_end)
    _maze_points_list.append(MAZE_CENTERLINE[_i] + _t[:, None] * _segments[_i])
    _linear_values_list.append((_cumulative_length[_i] + _t * _seg_lengths[_i]) / _total_length)

_MAZE_POINTS = np.concatenate(_maze_points_list, axis=0)
_LINEAR_VALUES = np.concatenate(_linear_values_list, axis=0)
_LINEAR_VALUES[0] = 0.0
_LINEAR_VALUES[-1] = 1.0


def apply_linearization(pos_2d):
    """Project (x, y) positions onto the U-maze centerline.

    Returns:
        linear_pos: shape (N,), progress along path [0, 1] (0 = shock, 1 = safe)
        lateral_dist: shape (N,), perpendicular distance from centerline
    """
    linear_pos = np.full(pos_2d.shape[0], np.nan)
    lateral_dist = np.full(pos_2d.shape[0], np.nan)
    for i in range(pos_2d.shape[0]):
        point = pos_2d[i]
        if np.any(np.isnan(point)):
            continue
        sq_dists = np.sum((point - _MAZE_POINTS) ** 2, axis=1)
        best = np.argmin(sq_dists)
        linear_pos[i] = _LINEAR_VALUES[best]
        lateral_dist[i] = np.sqrt(sq_dists[best])
    return linear_pos, lateral_dist


# ── CLI ──────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="Single-session CEBRA — linearized U-maze coordinate decoding")
    p.add_argument("--data-dir", type=str, required=True,
                   help="Directory containing parquet and json files")
    p.add_argument("--output-dir", type=str, default="results",
                   help="Directory for output figures and metrics")
    p.add_argument("--mouse", type=str, required=True,
                   help="Mouse/region identifier (e.g. M1199_PAG)")
    p.add_argument("--stride", type=int, default=4)
    p.add_argument("--window", type=int, default=108)
    p.add_argument("--device", type=str, default="auto",
                   choices=["auto", "cuda", "cpu"])
    # CEBRA hyperparameters
    p.add_argument("--model-architecture", type=str, default="offset20-model")
    p.add_argument("--output-dimension", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--learning-rate", type=float, default=3e-4)
    p.add_argument("--max-iterations", type=int, default=10000)
    p.add_argument("--time-offsets", type=int, default=20)
    p.add_argument("--conditional", type=str, default="time_delta")
    return p.parse_args()


def resolve_device(requested):
    if requested == "auto":
        if torch.cuda.is_available():
            try:
                torch.zeros(1, device="cuda")
                dev = "cuda"
                log(f"CUDA available — using GPU: {torch.cuda.get_device_name(0)}")
            except (RuntimeError, torch.cuda.CudaError):
                dev = "cpu"
                log(f"CUDA available but not usable — falling back to CPU")
        else:
            dev = "cpu"
            log("CUDA not available — falling back to CPU")
    else:
        dev = requested
        log(f"Using requested device: {dev}")
    return dev


# ── Data loading & feature extraction ────────────────────────────────────────

def load_data(args):
    """Load parquet + JSON, apply speedMask, linearize positions."""
    parquet_file = f"{args.mouse}_stride{args.stride}_win{args.window}_test.parquet"
    json_file = f"{args.mouse.split('_')[0]}_{args.mouse.split('_')[1]}.json"

    pq_path = os.path.join(args.data_dir, parquet_file)
    json_path = os.path.join(args.data_dir, json_file)

    if not os.path.exists(pq_path):
        sys.exit(f"ERROR: parquet not found: {pq_path}")
    if not os.path.exists(json_path):
        sys.exit(f"ERROR: JSON not found: {json_path}")

    with open(json_path, "r") as f:
        config = json.load(f)

    nGroups = config["nGroups"]
    nChannelsPerGroup = [config[f"group{g}"]["nChannels"] for g in range(nGroups)]
    log(f"nGroups={nGroups}, nChannelsPerGroup={nChannelsPerGroup}")

    df = pd.read_parquet(pq_path)
    log(f"Loaded {len(df)} samples")

    # speedMask filter
    mask = df["speedMask"].apply(lambda x: x[0] == True)
    df = df[mask].reset_index(drop=True)
    log(f"After speedMask filter: {len(df)} samples")

    # Linearize positions
    pos_2d = np.array([row[:2] for row in df["pos"].values])
    linear_pos, lateral_dist = apply_linearization(pos_2d)
    positions = np.column_stack([linear_pos, lateral_dist])

    log(f"Positions shape: {positions.shape}, "
        f"linear_progress=[{np.nanmin(linear_pos):.3f}, {np.nanmax(linear_pos):.3f}], "
        f"lateral_dist=[{np.nanmin(lateral_dist):.3f}, {np.nanmax(lateral_dist):.3f}]")

    return df, positions, nGroups, nChannelsPerGroup


def extract_features(df, nGroups, nChannelsPerGroup):
    """Mean/std waveform summary features, z-normalized."""
    NBINS = 32
    n_samples = len(df)
    total_features = sum(1 + 2 * nCh * NBINS for nCh in nChannelsPerGroup)
    features = np.zeros((n_samples, total_features), dtype=np.float32)

    for i in range(n_samples):
        row = df.iloc[i]
        col = 0
        for g in range(nGroups):
            nCh = nChannelsPerGroup[g]
            raw = np.array(row[f"group{g}"], dtype=np.float32)

            if len(raw) == 0:
                n_spikes = 0
                spikes = np.zeros((0, nCh, NBINS), dtype=np.float32)
            else:
                spikes = raw.reshape(-1, nCh, NBINS)
                nonzero = np.any(spikes != 0, axis=(1, 2))
                spikes = spikes[nonzero]
                n_spikes = len(spikes)

            features[i, col] = n_spikes
            col += 1

            waveform_len = nCh * NBINS
            if n_spikes > 0:
                features[i, col:col + waveform_len] = np.mean(spikes, axis=0).ravel()
                col += waveform_len
                features[i, col:col + waveform_len] = np.std(spikes, axis=0).ravel()
                col += waveform_len
            else:
                col += 2 * waveform_len

        if (i + 1) % 5000 == 0:
            log(f"  {i + 1}/{n_samples}")

    # Z-normalize
    mu = features.mean(axis=0)
    std = features.std(axis=0)
    std[std == 0] = 1.0
    features = (features - mu) / std

    log(f"Features shape: {features.shape}")
    return features


# ── Training ─────────────────────────────────────────────────────────────────

def train_model(X_train, y_train, args, device):
    """Train a single-session CEBRA model."""
    model = cebra.CEBRA(
        model_architecture=args.model_architecture,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        output_dimension=args.output_dimension,
        max_iterations=args.max_iterations,
        time_offsets=args.time_offsets,
        conditional=args.conditional,
        device=device,
        verbose=True,
    )
    model.fit(X_train, y_train)
    return model


# ── Evaluation ───────────────────────────────────────────────────────────────

def compute_metrics(y_true, y_pred):
    """Compute R², MSE, MAE, and median Euclidean error."""
    r2 = r2_score(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    euc = np.sqrt(np.sum((y_true - y_pred) ** 2, axis=1))
    return {"r2": r2, "mse": mse, "mae": mae, "median_euc": np.median(euc)}


def evaluate_decoders(model, X_train, X_test, y_train, y_test):
    """Evaluate with KNN (k=20) and Ridge (alpha=1.0) decoders."""
    emb_train = model.transform(X_train)
    emb_test = model.transform(X_test)

    # KNN decoder
    knn = KNeighborsRegressor(n_neighbors=20)
    knn.fit(emb_train, y_train)
    y_pred_knn = knn.predict(emb_test)
    metrics_knn = compute_metrics(y_test, y_pred_knn)
    log(f"  [KNN]   R²={metrics_knn['r2']:.4f} | MSE={metrics_knn['mse']:.4f} | "
        f"MAE={metrics_knn['mae']:.4f} | MedEuc={metrics_knn['median_euc']:.4f}")

    # Ridge decoder
    ridge = Ridge(alpha=1.0)
    ridge.fit(emb_train, y_train)
    y_pred_ridge = ridge.predict(emb_test)
    metrics_ridge = compute_metrics(y_test, y_pred_ridge)
    log(f"  [Ridge] R²={metrics_ridge['r2']:.4f} | MSE={metrics_ridge['mse']:.4f} | "
        f"MAE={metrics_ridge['mae']:.4f} | MedEuc={metrics_ridge['median_euc']:.4f}")

    return {
        "emb_train": emb_train,
        "emb_test": emb_test,
        "knn": {"y_pred": y_pred_knn, "metrics": metrics_knn},
        "ridge": {"y_pred": y_pred_ridge, "metrics": metrics_ridge},
    }


# ── CSV output ───────────────────────────────────────────────────────────────

def save_metrics_csv(results, output_dir, mouse):
    """Save 2-row CSV (knn, ridge) with decoder, r2, mse, mae, median_euc."""
    csv_path = os.path.join(output_dir, f"{mouse}_metrics.csv")
    fieldnames = ["decoder", "r2", "mse", "mae", "median_euc"]

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for name in ("knn", "ridge"):
            m = results[name]["metrics"]
            writer.writerow({
                "decoder": name,
                "r2": f"{m['r2']:.6f}",
                "mse": f"{m['mse']:.6f}",
                "mae": f"{m['mae']:.6f}",
                "median_euc": f"{m['median_euc']:.6f}",
            })

    log(f"Metrics saved to {csv_path}")


# ── Figures ──────────────────────────────────────────────────────────────────

def save_trajectory_figure(y_test, y_pred, decoder_name, metrics, output_dir, mouse):
    """Time series of linear_progress / lateral_distance true vs predicted."""
    fig, axs = plt.subplots(2, 1, figsize=(14, 6), sharex=True)

    axs[0].plot(y_test[:, 0], "b", label="True", alpha=0.7)
    axs[0].plot(y_pred[:, 0], "r", label="Predicted", alpha=0.7)
    axs[0].set_ylabel("Linear progress"); axs[0].legend()

    axs[1].plot(y_test[:, 1], "b", label="True", alpha=0.7)
    axs[1].plot(y_pred[:, 1], "r", label="Predicted", alpha=0.7)
    axs[1].set_ylabel("Lateral distance"); axs[1].set_xlabel("Test sample index")
    axs[1].legend()

    fig.suptitle(
        f"[{mouse}] {decoder_name.upper()} — R²={metrics['r2']:.4f}, "
        f"MedEuc={metrics['median_euc']:.4f}")
    plt.tight_layout()
    path = os.path.join(output_dir, f"{mouse}_trajectory_{decoder_name}.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log(f"Saved {path}")


def save_spatial_figure(y_test, y_pred, decoder_name, metrics, output_dir, mouse):
    """2D path plot true vs decoded (linear_progress vs lateral_distance)."""
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(y_test[:, 0], y_test[:, 1], "b-", alpha=0.3, linewidth=0.5, label="True path")
    ax.scatter(y_test[:, 0], y_test[:, 1], c="blue", s=3, alpha=0.3)
    ax.plot(y_pred[:, 0], y_pred[:, 1], "r-", alpha=0.3, linewidth=0.5, label="Decoded path")
    ax.scatter(y_pred[:, 0], y_pred[:, 1], c="red", s=3, alpha=0.3)
    ax.set_xlabel("Linear progress"); ax.set_ylabel("Lateral distance")
    ax.set_title(f"[{mouse}] 2D — {decoder_name.upper()} "
                 f"R²={metrics['r2']:.3f}, MedEuc={metrics['median_euc']:.4f}")
    ax.legend(); ax.set_aspect("auto")
    plt.tight_layout()
    path = os.path.join(output_dir, f"{mouse}_spatial_{decoder_name}.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log(f"Saved {path}")


def save_embeddings_figure(emb_train, emb_test, y_train, y_test, output_dir, mouse):
    """3D UMAP of train+test embeddings colored by linear progress."""
    emb_all = np.vstack([emb_train, emb_test])
    pos_all = np.vstack([y_train, y_test])
    color = pos_all[:, 0]  # linear progress
    color_norm = (color - color.min()) / (color.max() - color.min() + 1e-8)

    reducer = umap.UMAP(n_components=3, random_state=42)
    umap_emb = reducer.fit_transform(emb_all)

    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection="3d")
    sc = ax.scatter(umap_emb[:, 0], umap_emb[:, 1], umap_emb[:, 2],
                    c=color_norm, cmap="viridis", s=2, alpha=0.5)
    ax.set_xlabel("UMAP 1"); ax.set_ylabel("UMAP 2"); ax.set_zlabel("UMAP 3")
    fig.colorbar(sc, label="Linear progress")
    ax.set_title(f"CEBRA Embedding (UMAP 3D) — {mouse}")
    plt.tight_layout()
    path = os.path.join(output_dir, f"{mouse}_embeddings.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log(f"Saved {path}")


def save_loss_figure(model, output_dir, mouse):
    """Single training loss curve."""
    fig, ax = plt.subplots(figsize=(8, 5))
    loss = model.state_dict_["loss"]
    ax.plot(loss, color="steelblue", alpha=0.8)
    ax.set_xlabel("Iteration"); ax.set_ylabel("Loss")
    ax.set_title(f"Training Loss — {mouse}")
    plt.tight_layout()
    path = os.path.join(output_dir, f"{mouse}_loss.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log(f"Saved {path}")


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    log(f"CEBRA single-session (linearized) — mouse={args.mouse}")
    log(f"Args: {vars(args)}")

    device = resolve_device(args.device)

    # ── Load & prepare data ──
    df, positions, nGroups, nChannelsPerGroup = load_data(args)
    features = extract_features(df, nGroups, nChannelsPerGroup)

    # ── 90/10 temporal split ──
    n_samples = len(features)
    split = int(0.9 * n_samples)
    X_train, X_test = features[:split], features[split:]
    y_train, y_test = positions[:split], positions[split:]
    log(f"Train: {len(X_train)}, Test: {len(X_test)}")

    # ── Train ──
    log("Training CEBRA model...")
    t0 = time.time()
    model = train_model(X_train, y_train, args, device)
    log(f"Model trained in {time.time() - t0:.1f}s")

    # ── Evaluate ──
    log("Evaluating decoders...")
    results = evaluate_decoders(model, X_train, X_test, y_train, y_test)

    # ── Save outputs ──
    os.makedirs(args.output_dir, exist_ok=True)

    save_metrics_csv(results, args.output_dir, args.mouse)

    for decoder_name in ("knn", "ridge"):
        y_pred = results[decoder_name]["y_pred"]
        metrics = results[decoder_name]["metrics"]
        save_trajectory_figure(y_test, y_pred, decoder_name, metrics,
                               args.output_dir, args.mouse)
        save_spatial_figure(y_test, y_pred, decoder_name, metrics,
                            args.output_dir, args.mouse)

    save_embeddings_figure(results["emb_train"], results["emb_test"],
                           y_train, y_test, args.output_dir, args.mouse)
    save_loss_figure(model, args.output_dir, args.mouse)

    # ── Summary ──
    log(f"\n{'='*60}")
    log(f"Results — {args.mouse} (linearized)")
    log(f"{'='*60}")
    for name in ("knn", "ridge"):
        m = results[name]["metrics"]
        log(f"  {name.upper():5s} — R²={m['r2']:.4f} | MSE={m['mse']:.4f} | "
            f"MAE={m['mae']:.4f} | MedEuc={m['median_euc']:.4f}")
    log(f"Output dir: {args.output_dir}")
    log("Done.")


if __name__ == "__main__":
    main()

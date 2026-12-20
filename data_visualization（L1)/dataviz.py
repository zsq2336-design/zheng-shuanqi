# D:\nn_lab\zsq\data_visualization\dataviz.py
import sys
sys.path.append(r"D:\nn_lab\zsq")

from pathlib import Path
from collections import Counter

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score

from pytorch.common.datasets_parsers.av_parser import AVDBParser

# ================== 路径配置 ==================
RYERSON_ROOT = Path(r"D:\学习\研二（上）\神经网络\实验\Ryerson")
TRAIN_META = RYERSON_ROOT / "train_data_with_landmarks.txt"
OUT_DIR = Path(__file__).resolve().parent / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 2026
TARGET_CLASSES = [7, 8]  # 老师要求：disgust(7) 与 surprised(8)
# ==============================================


def get_data():
    parser = AVDBParser(
        dataset_root=RYERSON_ROOT,
        file_list=TRAIN_META,
        max_num_clips=0,      # 全量加载，不人为限制
        ungroup=False,
        load_image=False,
    )
    data = parser.get_data()
    print("clips count:", len(data))
    return data


def calc_features(data):
    """每个 clip 内逐帧算鼻尖到其余关键点距离并除以眼距，再沿帧求平均"""
    feats, targets = [], []

    for clip in data:
        if not clip.data_samples:
            continue

        frame_vecs = []
        for sample in clip.data_samples:
            lm = np.asarray(sample.landmarks, dtype=np.float32)
            eye_dist = np.linalg.norm(lm[36] - lm[45])
            if eye_dist < 1e-6:
                eye_dist = 1.0

            nose = lm[30]
            dist = np.linalg.norm(lm - nose, axis=1) / eye_dist
            frame_vecs.append(dist)

        if not frame_vecs:
            continue

        clip_vec = np.mean(np.stack(frame_vecs, axis=0), axis=0)
        feats.append(clip_vec)
        targets.append(int(clip.labels))

    return np.asarray(feats, dtype=np.float32), np.asarray(targets, dtype=np.int32)


def run_pca_tsne(feat, targets):
    print("全部类别分布:", Counter(targets.tolist()))

    mask = np.isin(targets, TARGET_CLASSES)
    X = feat[mask]
    y = targets[mask]
    print("选取类别:", TARGET_CLASSES, "样本数:", len(y))

    pca = PCA(n_components=2, random_state=SEED)
    Z_pca = pca.fit_transform(X)

    tsne = TSNE(
        n_components=2,
        perplexity=30,
        learning_rate="auto",
        init="pca",
        random_state=SEED,
    )
    Z_tsne = tsne.fit_transform(X)

    sil_pca = silhouette_score(Z_pca, y)
    sil_tsne = silhouette_score(Z_tsne, y)
    print(f"PCA   silhouette score: {sil_pca:.4f}")
    print(f"t-SNE silhouette score: {sil_tsne:.4f}")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), dpi=220)
    for ax, Z, name, score in [
        (axes[0], Z_pca, "PCA", sil_pca),
        (axes[1], Z_tsne, "t-SNE", sil_tsne),
    ]:
        for cls in TARGET_CLASSES:
            m = y == cls
            ax.scatter(Z[m, 0], Z[m, 1], s=16, alpha=0.75, label=f"Class {cls}")
        ax.set_title(f"{name} (Silhouette = {score:.4f})")
        ax.set_xlabel("Dim 1")
        ax.set_ylabel("Dim 2")
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend()

    plt.tight_layout()
    save_path = OUT_DIR / "exp1_pca_tsne_class7_vs_8.png"
    plt.savefig(save_path, bbox_inches="tight")
    print("图片已保存:", save_path)


if __name__ == "__main__":
    data = get_data()
    feat, targets = calc_features(data)
    run_pca_tsne(feat, targets)
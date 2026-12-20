import sys
sys.path.append("../../")

import os
import pickle
import random
from pathlib import Path

import numpy as np
from tqdm import tqdm
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.decomposition import PCA

from accuracy import Accuracy
from pytorch.common.datasets_parsers.av_parser import AVDBParser

# ================= 新路径配置 =================
RYERSON_ROOT = Path(r"D:\学习\研二（上）\神经网络\实验\Ryerson")
TRAIN_META = RYERSON_ROOT / "train_data_with_landmarks.txt"
TEST_META = RYERSON_ROOT / "test_data_with_landmarks.txt"
EXP_NAME = "exp2_keypoints_svm_zsq"
# ==============================================


def load_dataset(meta_file, max_num_clips=0):
    parser = AVDBParser(
        dataset_root=RYERSON_ROOT,
        file_list=meta_file,
        max_num_clips=max_num_clips,
        max_num_samples=0,
        ungroup=False,
        load_image=False,
    )
    clips = parser.get_data()
    print("clips count:", len(clips))
    return clips


def extract_keypoint_features(clips):
    """
    对每个 clip 内的每一帧：
    计算鼻尖到其余 68 点的距离，除以两眼间距做归一化。
    返回帧级特征 X 和帧级标签 y。
    """
    X_list = []
    y_list = []

    for clip in clips:
        for sample in clip.data_samples:
            # 必须转 numpy，否则 list - list 会报错
            lm = np.asarray(sample.landmarks, dtype=np.float32)  # (68, 2)

            eye_left = lm[36]
            eye_right = lm[45]
            eye_dist = np.linalg.norm(eye_left - eye_right)
            if eye_dist < 1e-6:
                eye_dist = 1.0

            nose = lm[30]
            feat = np.linalg.norm(lm - nose, axis=1) / eye_dist  # (68,)

            X_list.append(feat)
            y_list.append(int(sample.labels))

    return np.asarray(X_list, dtype=np.float32), np.asarray(y_list, dtype=np.int32)


def classification(X_train, X_test, y_train, y_test, acc_fn):
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    print("Training SVM...")
    clf = SVC(kernel="rbf", C=10.0, gamma="scale")
    clf.fit(X_train_s, y_train)

    print("Predicting...")
    pred = clf.predict(X_test_s)

    acc_fn.by_frames(pred)
    acc_fn.by_clips(pred)


if __name__ == "__main__":
    print("Loading train data...")
    train_clips = load_dataset(TRAIN_META)
    print("Loading test data...")
    test_clips = load_dataset(TEST_META)

    print("Extracting train features...")
    X_train, y_train = extract_keypoint_features(train_clips)
    print("Extracting test features...")
    X_test, y_test = extract_keypoint_features(test_clips)
    print("Train shape:", X_train.shape, "Test shape:", X_test.shape)

    acc_fn = Accuracy(test_clips, experiment_name=EXP_NAME)

    classification(X_train, X_test, y_train, y_test, acc_fn)
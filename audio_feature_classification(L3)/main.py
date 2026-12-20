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
import librosa

from accuracy import Accuracy
from pytorch.common.datasets_parsers.av_parser import AVDBParser

# ================= 新路径配置 =================
RYERSON_ROOT = Path(r"D:\学习\研二（上）\神经网络\实验\Ryerson")
TRAIN_META = RYERSON_ROOT / "train_data_with_landmarks.txt"
TEST_META = RYERSON_ROOT / "test_data_with_landmarks.txt"
EXP_NAME = "exp3_audio_svm_zsq"
# ==============================================


def load_clips(meta_file, max_num_clips=0):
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


def fix_audio_path(raw_path):
    """
    clip.wav_rel_path 少了 Audio 这一层，
    从 .../Ryerson/Actor_XX/xxx.wav 修正为 .../Ryerson/Audio/Actor_XX/xxx.wav
    """
    p = Path(raw_path)
    return p.parent.parent / "Audio" / p.parent.name / p.name


def extract_audio_features(clips):
    """
    提取 MFCC (40) + Delta + Delta-Delta，
    沿时间求均值和标准差，拼成 240 维特征。
    标签直接用 clip.labels，保证和特征一一对应。
    """
    X_list = []
    y_list = []

    for clip in tqdm(clips, desc="audio features", unit="files"):
        wav_path = fix_audio_path(clip.wav_rel_path)
        if not wav_path.exists():
            continue

        try:
            y, sr = librosa.load(str(wav_path), sr=22050)
            mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
            d1 = librosa.feature.delta(mfcc)
            d2 = librosa.feature.delta(mfcc, order=2)

            feat = np.concatenate([
                mfcc.mean(axis=1), mfcc.std(axis=1),
                d1.mean(axis=1), d1.std(axis=1),
                d2.mean(axis=1), d2.std(axis=1),
            ])
            X_list.append(feat.astype(np.float32))
            y_list.append(int(clip.labels))
        except Exception as e:
            print(f"skip {wav_path}: {e}")

    return np.asarray(X_list, dtype=np.float32), np.asarray(y_list, dtype=np.int32)


def classification(X_train, X_test, y_train, y_test, acc_fn):
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    print("Training SVM...")
    clf = SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced")
    clf.fit(X_train_s, y_train)

    print("Predicting...")
    pred = clf.predict(X_test_s)

    acc_fn.by_clips(pred)


if __name__ == "__main__":
    print("Loading train data...")
    train_clips = load_clips(TRAIN_META)
    print("Loading test data...")
    test_clips = load_clips(TEST_META)

    print("Extracting train audio features...")
    X_train, y_train = extract_audio_features(train_clips)
    print("Extracting test audio features...")
    X_test, y_test = extract_audio_features(test_clips)
    print("Train shape:", X_train.shape, "Test shape:", X_test.shape)

    acc_fn = Accuracy(test_clips, experiment_name=EXP_NAME)

    classification(X_train, X_test, y_train, y_test, acc_fn)
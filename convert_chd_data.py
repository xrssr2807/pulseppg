"""
将 chd_ppg 的 .pkl 文件转换为 pulseppg eval 管线期望的 .npy 格式。
数据: (1000,) → (1, 1000), 标签已经是 0/1 二分类。
"""
import os
import sys
sys.path.insert(0, os.path.dirname(__file__))

import pickle
import json
import numpy as np
from tqdm import tqdm

PKL_DIR = "/root/autodl-tmp/chd_ppg/ppg_chd"
SPLIT_PATH = "/root/autodl-tmp/chd_ppg/train_test_split.json"
OUT_DIR = "/root/autodl-tmp/pulseppg/pulseppg/data/datasets/chd_downstream"
os.makedirs(OUT_DIR, exist_ok=True)

with open(SPLIT_PATH) as f:
    split = json.load(f)

train_files = set(split["train"])
test_files = set(split["test"])

X_train, y_train = [], []
X_test, y_test = [], []

for fname in tqdm(sorted(os.listdir(PKL_DIR)), desc="转换中"):
    if not fname.endswith(".pkl"):
        continue
    with open(os.path.join(PKL_DIR, fname), "rb") as f:
        sample = pickle.load(f)

    x = sample["data"].astype(np.float32)           # (1000,)
    x = np.expand_dims(x, axis=0)                    # (1, 1000)  channels, time
    y = sample["label"][0]["class"]                  # already 0/1

    if fname in train_files:
        X_train.append(x)
        y_train.append(y)
    elif fname in test_files:
        X_test.append(x)
        y_test.append(y)

X_train = np.stack(X_train, axis=0)   # (N_train, 1, 1000)
y_train = np.array(y_train, dtype=np.int64)
X_test = np.stack(X_test, axis=0)     # (N_test, 1, 1000)
y_test = np.array(y_test, dtype=np.int64)

# 从训练集中分出 val (80/20)
np.random.seed(42)
idx = np.random.permutation(len(X_train))
split_point = int(len(X_train) * 0.8)
train_idx = idx[:split_point]
val_idx = idx[split_point:]

# 保存
np.save(os.path.join(OUT_DIR, "train_X.npy"), X_train[train_idx])
np.save(os.path.join(OUT_DIR, "train_y.npy"), y_train[train_idx])
np.save(os.path.join(OUT_DIR, "val_X.npy"), X_train[val_idx])
np.save(os.path.join(OUT_DIR, "val_y.npy"), y_train[val_idx])
np.save(os.path.join(OUT_DIR, "test_X.npy"), X_test)
np.save(os.path.join(OUT_DIR, "test_y.npy"), y_test)

print(f"训练集: {len(train_idx)}, 验证集: {len(val_idx)}, 测试集: {len(X_test)}")
print(f"训练集标签: 0={np.sum(y_train[train_idx]==0)}, 1={np.sum(y_train[train_idx]==1)}")
print(f"测试集标签: 0={np.sum(y_test==0)}, 1={np.sum(y_test==1)}")
print(f"数据已保存到 {OUT_DIR}")

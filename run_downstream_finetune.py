"""
使用 pulseppg eval 管线进行下游微调（线性探测）。
加载预训练 ResNet1D → 提取特征 → LogisticRegression 分类
"""
import os
import sys
sys.path.insert(0, os.path.dirname(__file__))

import torch
import numpy as np

from pulseppg.eval.Classify.linear_probe import Model as EvalModel
from pulseppg.eval.Base_Eval import Base_EvalConfig
from pulseppg.nets.Base_Nets import Base_NetConfig
from pulseppg.data.Base_Dataset import SupervisedDataConfig
from pulseppg.utils.utils import set_seed

set_seed(42)
torch.backends.cudnn.benchmark = True

# ── 1. 加载预训练好的 ResNet1D encoder ─────────────────────
CKPT_PATH = "pulseppg/experiments/out/pulseppg/checkpoint_best.pkl"
checkpoint = torch.load(CKPT_PATH, map_location="cpu")

net_config = Base_NetConfig(
    net_folder="ResNet1D",
    net_file="ResNet1D_Net",
    params={
        "in_channels": 1,
        "base_filters": 128,
        "kernel_size": 11,
        "stride": 2,
        "groups": 1,
        "n_block": 12,
        "finalpool": "max",
    },
)

from pulseppg.utils.imports import import_net
net = import_net(net_config)
net.load_state_dict(checkpoint["net"])
print(f"已加载预训练模型，来源 epoch {checkpoint['epoch']}, val_loss={checkpoint['test_loss']:.6f}")

# ── 2. 加载下游数据 ────────────────────────────────────────
DATA_DIR = "pulseppg/data/datasets/downstream"

train_X = torch.Tensor(np.load(os.path.join(DATA_DIR, "train_X.npy")))
train_y = np.load(os.path.join(DATA_DIR, "train_y.npy"))
val_X = torch.Tensor(np.load(os.path.join(DATA_DIR, "val_X.npy")))
val_y = np.load(os.path.join(DATA_DIR, "val_y.npy"))
test_X = torch.Tensor(np.load(os.path.join(DATA_DIR, "test_X.npy")))
test_y = np.load(os.path.join(DATA_DIR, "test_y.npy"))

print(f"train: {train_X.shape}, val: {val_X.shape}, test: {test_X.shape}")
print(f"train labels: 0={np.sum(train_y==0)}, 1={np.sum(train_y==1)}")
print(f"test labels:  0={np.sum(test_y==0)}, 1={np.sum(test_y==1)}")

# ── 3. 构建 eval config 和 eval model ─────────────────────
data_config = SupervisedDataConfig(
    data_folder=DATA_DIR,
    X_annotates=[""],
    y_annotate="",
)

eval_config = Base_EvalConfig(
    model_folder="Classify",
    model_file="linear_probe",
    data_config=data_config,
    name="downstream_binary",
)
# Base_EvalConfig 没有 net_config 参数，需要手动设置
eval_config.net_config = net_config
eval_config.set_device(torch.device("cuda:0"))
eval_config.set_rundir("downstream_finetune")

eval_model = EvalModel(
    eval_config,
    train_data=train_X,
    train_labels=train_y,
    val_data=val_X,
    val_labels=val_y,
    test_data=test_X,
    test_labels=test_y,
)
eval_model.setup_eval(trained_net=net.cuda())

# ── 4. 训练 & 测试 ─────────────────────────────────────────
print("\n>>> 开始线性探测训练（LogisticRegression + GridSearchCV）...")
eval_model.fit()

print("\n>>> 开始测试集评估...")
metrics = eval_model.test()
print("\n========== 下游微调结果 ==========")
for k, v in metrics.items():
    print(f"  {k}: {v:.4f}")

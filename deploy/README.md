# PulsePPG 远程服务器部署说明

## 服务器配置
- **OS**: Ubuntu 22.04
- **Python**: 3.10 (Miniconda)
- **CUDA**: 11.8
- **GPU**: RTX 4090 (24GB) × 1
- **CPU**: 16 vCPU Intel Xeon Gold 6430
- **RAM**: 120GB

## 部署步骤

### 1. 上传代码
```bash
# 在本地执行
scp -r /path/to/pulseppg root@<server_ip>:/root/autodl-tmp/
```

### 2. 安装环境
```bash
ssh root@<server_ip>
cd /root/autodl-tmp/pulseppg
chmod +x deploy/remote_setup.sh
bash deploy/remote_setup.sh
```

### 3. 准备数据
将训练数据上传到 `/root/autodl-tmp/our_data/`，分为三个子目录：
```
/root/autodl-tmp/our_data/
├── train/  (约 80,808 个 .npy 文件)
├── val/    (约 17,316 个 .npy 文件)
└── test/   (约 17,316 个 .npy 文件)
```

每个 `.npy` 文件格式：`(1, 3000)` float32（channels=1, time=3000）

### 4. 预训练模型
MotifDist 预训练 checkpoint 需要放在：
```
/root/autodl-tmp/pulseppg/experiments/out/motifdist/checkpoint_best.pkl
```

### 5. 启动训练
```bash
conda activate pulseppg
python run_exp.py -c pulseppg --train_only
```

## 关键配置修改

| 文件 | 修改内容 |
|------|----------|
| `run_exp.py` | 移除本地 cuDNN hack，改为通用 conda lib 路径 |
| `PulsePPG_expconfigs.py` | 数据路径改为 `/root/autodl-tmp/our_data` |
| `MotifDist_expconfigs.py` | 同上 |
| `RelCon_Model.py` | num_workers 改为 4 |
| `utils.py` | 启用 cuDNN benchmark |

## 预期性能
- GPU 利用率: >90%
- 显存占用: ~4-8GB (24GB 的 20-30%)
- 每个 epoch 约 1-2 小时（取决于 num_workers 和 IO 速度）

## 故障排查

### cuDNN 兼容性问题
如果出现 `RuntimeError: GET was unable to find an engine` 错误：
```bash
# 在 run_exp.py 开头添加 conda lib 路径
export LD_LIBRARY_PATH=~/miniconda3/lib:$LD_LIBRARY_PATH
```

### 显存不足
修改 `RelCon_Model.py` 中 `chunk_size` 参数（默认 2，可改为 1）

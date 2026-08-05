# DINOv2 通用 Linux 训练套件

这是一套覆盖在 Meta 官方 `facebookresearch/dinov2` 仓库之上的训练代码和中文教程，用于：

- 在 Linux + NVIDIA GPU 上验证 DINOv2 训练环境；
- 使用任意目录中的 RGB 图片进行无标签自监督训练；
- 单卡或单机多卡训练；
- 随机初始化从头训练 ViT-B/14；
- 从官方 DINOv2 ViT-B/14 权重继续自监督训练；
- 正确计算训练 step、保存 checkpoint 和断点续训。

它不复制或改写官方训练主体。真正执行训练的仍是官方：

```text
dinov2/train/train.py
```

本套件只做三件事：

1. 新增一个通用的 `ImageList` 数据集类；
2. 提供从图片目录生成 manifest 的脚本；
3. 提供配置文件、启动脚本和环境检查工具。

套件已按官方仓库 commit：

```text
7764ea0f912e53c92e82eb78a2a1631e92725fc8
```

核对。若你使用未来版本，安装脚本会警告，但仍会先检查所需代码锚点，找不到时会停止，不会盲目修改。

---

## 1. 套件目录

```text
dinov2_linux_training_kit/
├── README_zh.md
├── LICENSE
├── install_custom_dataset.py
├── configs/
│   ├── vits14_smoke.yaml
│   ├── vitb14_scratch.yaml
│   └── vitb14_continue.yaml
├── launch/
│   ├── smoke_1gpu.sh
│   ├── train_1gpu.sh
│   └── train_multigpu.sh
├── scripts/
│   ├── build_manifest.py
│   ├── calculate_schedule.py
│   ├── check_environment.py
│   ├── make_demo_dataset.py
│   └── wrap_pretrained_weights.py
└── src/
    └── image_list.py
```

---

## 2. 系统要求

建议：

- Linux；
- NVIDIA GPU；
- NVIDIA 驱动正常；
- Conda 或 Mamba；
- Git；
- 足够的本地磁盘空间；
- 多卡训练时 GPU 间的 NCCL 通信正常。

官方仓库 README 当前说明其训练代码经过验证的组合是 PyTorch 2.0、xFormers 0.0.18 和 Linux。为了最大限度减少兼容问题，第一次运行建议优先采用官方 `conda.yaml`。

如果你的 GPU 很新，旧版 PyTorch 不识别该架构，则需要根据 [PyTorch 官方安装页](https://pytorch.org/get-started/locally/) 安装兼容的新版本 PyTorch/CUDA，并选择匹配的 xFormers。PyTorch、torchvision 和 xFormers 不能随意混装。

---

## 3. 克隆官方 DINOv2

假设统一把代码放在 `/data/code`：

```bash
mkdir -p /data/code
cd /data/code

git clone https://github.com/facebookresearch/dinov2.git
cd dinov2
git rev-parse HEAD
```

如果希望严格使用本套件核对过的版本：

```bash
git checkout 7764ea0f912e53c92e82eb78a2a1631e92725fc8
```

记录 commit 后再开始实验，训练中不要随意更新仓库。

---

## 4. 创建官方环境

在官方 DINOv2 仓库根目录执行：

```bash
cd /data/code/dinov2
conda env create -f conda.yaml
conda activate dinov2
```

确认基本包：

```bash
python - <<'PY'
import torch
import torchvision
import xformers

print("torch:", torch.__version__)
print("torchvision:", torchvision.__version__)
print("xformers:", xformers.__version__)
print("CUDA available:", torch.cuda.is_available())
print("CUDA runtime:", torch.version.cuda)
print("GPU count:", torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    print(i, torch.cuda.get_device_name(i))
PY
```

如果 `torch.cuda.is_available()` 为 `False`，先修复 PyTorch/CUDA 环境，不要继续训练。

---

## 5. 安装通用图片数据集

假设本套件解压到：

```text
/data/code/dinov2_linux_training_kit
```

执行：

```bash
cd /data/code/dinov2_linux_training_kit

python install_custom_dataset.py \
  --repo /data/code/dinov2
```

安装脚本会：

1. 复制：

   ```text
   src/image_list.py
   ```

   到：

   ```text
   /data/code/dinov2/dinov2/data/datasets/image_list.py
   ```

2. 在官方 `dinov2/data/datasets/__init__.py` 中注册 `ImageList`；
3. 在官方 `dinov2/data/loaders.py` 中注册数据集字符串 `ImageList`；
4. 修改前为两个官方文件创建一次 `.before_image_list` 备份；
5. 安装后再次校验。

检查安装：

```bash
python install_custom_dataset.py \
  --repo /data/code/dinov2 \
  --check
```

应输出：

```text
ImageList adapter check: OK
```

然后做完整环境检查：

```bash
conda activate dinov2

python scripts/check_environment.py \
  --repo /data/code/dinov2
```

---

## 6. 数据如何组织

### 6.1 最简单的目录结构

DINOv2 自监督训练不使用类别标签。图片可以直接放在一个目录或任意层级的子目录中：

```text
/data/datasets/my_images/train/
├── image_000001.jpg
├── image_000002.png
├── folder_a/
│   ├── image_000003.jpg
│   └── image_000004.jpg
└── folder_b/
    └── subfolder/
        ├── image_000005.tif
        └── image_000006.webp
```

也可以保留传统分类目录：

```text
/data/datasets/my_images/train/
├── class_a/
│   ├── a001.jpg
│   └── a002.jpg
└── class_b/
    ├── b001.jpg
    └── b002.jpg
```

但在 SSL 训练阶段，`class_a` 和 `class_b` 不会被当作监督标签使用。

默认支持：

```text
.jpg .jpeg .png .bmp .webp .tif .tiff
```

所有图像都会由官方 DINOv2 decoder 转为 RGB。

### 6.2 为什么要生成 manifest

训练时不应该让每个 GPU 进程都重新递归扫描几百万个小文件。本套件先生成一次：

```text
train_manifest.npy
```

它保存相对于图片根目录的路径，并使用固定宽度字符串和 NumPy memory map。这样：

- 启动更快；
- 多进程不会复制大量 Python 字符串；
- 每次实验使用完全相同的数据清单；
- 可以记录图片总数。

### 6.3 生成 manifest

```bash
conda activate dinov2

cd /data/code/dinov2_linux_training_kit

python scripts/build_manifest.py \
  --root /data/datasets/my_images/train \
  --output /data/datasets/my_images/train_manifest.npy \
  --check-decode 1000
```

输出包括：

```text
train_manifest.npy
train_manifest.npy.json
```

JSON 文件记录图片数、扩展名、路径长度和抽样解码检查结果。

如果输出文件已存在，脚本会停止。确认确实要重建时才加：

```bash
--overwrite
```

### 6.4 路径限制

官方 DINOv2 的 dataset string 用冒号 `:` 分隔字段，因此：

- `DATA_ROOT`；
- `MANIFEST`；
- `OUTPUT_DIR`；
- `CONFIG`

这些路径中不要包含冒号。普通 Linux 绝对路径通常没有这个问题。

---

## 7. 先运行 20 step 冒烟测试

这一步使用：

- 自动生成的 64 张 RGB 演示图片；
- ViT-S/14；
- batch size 2；
- 2 个 local crops；
- 总计 20 step。

它只检查整条训练链路，不用于得到有效模型。

```bash
conda activate dinov2

cd /data/code/dinov2_linux_training_kit

REPO_DIR=/data/code/dinov2 \
CUDA_VISIBLE_DEVICES=0 \
bash launch/smoke_1gpu.sh
```

脚本会依次：

1. 检查 `ImageList` 是否已经安装；
2. 创建演示图片；
3. 创建 manifest；
4. 调用 `torchrun`；
5. 执行官方 DINOv2 训练入口。

成功时应看到训练迭代从 0 走到约 20，并在：

```text
dinov2_linux_training_kit/work/smoke_output
```

生成配置、日志和 checkpoint。

如果该目录已经有旧结果，脚本会停止而不是覆盖。可通过新的路径重跑：

```bash
REPO_DIR=/data/code/dinov2 \
OUTPUT_DIR=/data/outputs/dinov2_smoke_02 \
CUDA_VISIBLE_DEVICES=0 \
bash launch/smoke_1gpu.sh
```

---

## 8. 从随机初始化开始训练 ViT-B/14

配置：

```text
configs/vitb14_scratch.yaml
```

默认设置：

```text
模型：ViT-B/14
输入 global crop：224×224
local crop：98×98
local crop 数量：8
每卡 batch：4
OFFICIAL_EPOCH_LENGTH：1000
optim.epochs：100
总 step：100000
```

### 8.1 单卡

```bash
conda activate dinov2

cd /data/code/dinov2_linux_training_kit

REPO_DIR=/data/code/dinov2 \
DATA_ROOT=/data/datasets/my_images/train \
MANIFEST=/data/datasets/my_images/train_manifest.npy \
OUTPUT_DIR=/data/outputs/dinov2_vitb14_scratch_1gpu \
CONFIG=/data/code/dinov2_linux_training_kit/configs/vitb14_scratch.yaml \
CUDA_VISIBLE_DEVICES=0 \
bash launch/train_1gpu.sh
```

### 8.2 单机四卡

```bash
conda activate dinov2

cd /data/code/dinov2_linux_training_kit

REPO_DIR=/data/code/dinov2 \
DATA_ROOT=/data/datasets/my_images/train \
MANIFEST=/data/datasets/my_images/train_manifest.npy \
OUTPUT_DIR=/data/outputs/dinov2_vitb14_scratch_4gpu \
CONFIG=/data/code/dinov2_linux_training_kit/configs/vitb14_scratch.yaml \
CUDA_VISIBLE_DEVICES=0,1,2,3 \
NPROC_PER_NODE=4 \
bash launch/train_multigpu.sh
```

### 8.3 临时覆盖配置

启动脚本会把它后面的参数原样传给 OmegaConf。例如只训练 5000 step：

```bash
REPO_DIR=/data/code/dinov2 \
DATA_ROOT=/data/datasets/my_images/train \
MANIFEST=/data/datasets/my_images/train_manifest.npy \
OUTPUT_DIR=/data/outputs/dinov2_vitb14_test_5k \
CONFIG=/data/code/dinov2_linux_training_kit/configs/vitb14_scratch.yaml \
CUDA_VISIBLE_DEVICES=0 \
bash launch/train_1gpu.sh \
  train.OFFICIAL_EPOCH_LENGTH=1000 \
  optim.epochs=5 \
  evaluation.eval_period_iterations=1000
```

如果显存不足：

```bash
bash launch/train_1gpu.sh \
  train.batch_size_per_gpu=2
```

如果显存仍不足，可在验证代码能运行之后再临时减少 local crops：

```bash
bash launch/train_1gpu.sh \
  train.batch_size_per_gpu=2 \
  crops.local_crops_number=4
```

这会改变训练 recipe，正式实验必须记录。

---

## 9. 从官方 ViT-B/14 权重继续训练

### 9.1 下载官方非 register 权重

```bash
mkdir -p /data/weights

wget \
  https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_pretrain.pth \
  -O /data/weights/dinov2_vitb14_pretrain.pth
```

### 9.2 转换为 SSL 初始化格式

官方发布文件是 backbone state dict，而当前训练代码的：

```text
student.pretrained_weights
```

读取：

```python
checkpoint["model"]
```

所以先包装一次：

```bash
conda activate dinov2
cd /data/code/dinov2_linux_training_kit

python scripts/wrap_pretrained_weights.py \
  --input /data/weights/dinov2_vitb14_pretrain.pth \
  --output /data/weights/dinov2_vitb14_ssl_init.pth
```

### 9.3 单卡继续训练

```bash
REPO_DIR=/data/code/dinov2 \
DATA_ROOT=/data/datasets/my_images/train \
MANIFEST=/data/datasets/my_images/train_manifest.npy \
OUTPUT_DIR=/data/outputs/dinov2_vitb14_continue_1gpu \
CONFIG=/data/code/dinov2_linux_training_kit/configs/vitb14_continue.yaml \
PRETRAINED_WEIGHTS=/data/weights/dinov2_vitb14_ssl_init.pth \
CUDA_VISIBLE_DEVICES=0 \
bash launch/train_1gpu.sh
```

### 9.4 四卡继续训练

```bash
REPO_DIR=/data/code/dinov2 \
DATA_ROOT=/data/datasets/my_images/train \
MANIFEST=/data/datasets/my_images/train_manifest.npy \
OUTPUT_DIR=/data/outputs/dinov2_vitb14_continue_4gpu \
CONFIG=/data/code/dinov2_linux_training_kit/configs/vitb14_continue.yaml \
PRETRAINED_WEIGHTS=/data/weights/dinov2_vitb14_ssl_init.pth \
CUDA_VISIBLE_DEVICES=0,1,2,3 \
NPROC_PER_NODE=4 \
bash launch/train_multigpu.sh
```

非 register 权重对应：

```yaml
student:
  num_register_tokens: 0
```

不要把非 register 权重载入 register 架构。

---

## 10. 如何设置训练长度

官方训练循环使用：

```text
max_iter = optim.epochs × train.OFFICIAL_EPOCH_LENGTH
```

这里的 `optim.epochs` 不是普通意义上的完整数据遍历次数。

本套件提供计算工具。例如：

```bash
python scripts/calculate_schedule.py \
  --num-images 1000000 \
  --batch-per-gpu 8 \
  --gpus 4 \
  --passes 2 \
  --official-epoch-length 1000
```

它会给出：

- global batch；
- 目标采样图像数；
- 所需 step；
- 应配置的 `optim.epochs`；
- 实际等价数据遍历次数。

基本公式：

```text
global_batch = batch_size_per_gpu × GPU 数
source_images_seen = step × global_batch
```

从 1 卡改成 4 卡、每卡 batch 不变时，每个 step 处理约 4 倍源图像。为了保持相同数据预算，总 step 通常应缩短约 4 倍。

---

## 11. 最需要修改的配置

### `train.batch_size_per_gpu`

每张 GPU 的源图像数。先从 2 或 4 开始，根据显存逐步增加。

### `train.num_workers`

每个 GPU 进程的数据 worker 数。先测试 4、8、12，不是越大越快。

### `train.OFFICIAL_EPOCH_LENGTH`

调度器定义的伪 epoch 长度。建议保持 1000，方便直接读取 step。

### `optim.epochs`

总 step 为：

```text
optim.epochs × OFFICIAL_EPOCH_LENGTH
```

### `optim.base_lr`

官方代码会按 global batch 做平方根缩放：

```text
actual_lr =
base_lr × sqrt(global_batch / 1024)
```

日志若显示：

```text
lr: 0.0000
```

不一定为零，可能只是格式只显示四位小数。查看输出目录里的 `config.yaml` 或 `training_metrics.json`。

### `crops.local_crops_number`

官方默认为 8。减少它可节省显存和计算，但会改变训练 recipe。

### `evaluation.eval_period_iterations`

每隔多少 step 导出一次 teacher checkpoint。

---

## 12. 输出文件

训练输出目录通常包含：

```text
OUTPUT_DIR/
├── config.yaml
├── log.txt
├── training_metrics.json
├── model_*.rank_*.pth
└── eval/
    └── training_*/
        └── teacher_checkpoint.pth
```

用途：

- `config.yaml`：最终合并并缩放后的真实配置；
- `training_metrics.json`：loss、lr、weight decay、teacher momentum；
- `model_*.rank_*.pth`：FSDP 训练状态，用于恢复；
- `teacher_checkpoint.pth`：下游评估和特征提取通常使用它。

---

## 13. 断点续训

同一个实验正常中断后，保持：

- 同一官方代码 commit；
- 同一配置；
- 同一 GPU 数/world size；
- 同一个输出目录。

设置：

```bash
RESUME=1
```

例如：

```bash
REPO_DIR=/data/code/dinov2 \
DATA_ROOT=/data/datasets/my_images/train \
MANIFEST=/data/datasets/my_images/train_manifest.npy \
OUTPUT_DIR=/data/outputs/dinov2_vitb14_scratch_4gpu \
CONFIG=/data/code/dinov2_linux_training_kit/configs/vitb14_scratch.yaml \
CUDA_VISIBLE_DEVICES=0,1,2,3 \
NPROC_PER_NODE=4 \
RESUME=1 \
bash launch/train_multigpu.sh
```

不设置 `RESUME=1` 时，如果输出目录非空，启动脚本会停止，避免意外覆盖。

不要默认把单卡 FSDP checkpoint 直接改成四卡恢复。改变 world size 时，更稳妥的是新建 run，并从导出的 consolidated teacher backbone 初始化。

---

## 14. 常见问题

### 14.1 `Unsupported dataset "ImageList"`

重新安装并检查：

```bash
python install_custom_dataset.py \
  --repo /data/code/dinov2

python install_custom_dataset.py \
  --repo /data/code/dinov2 \
  --check
```

同时确认：

```bash
export PYTHONPATH=/data/code/dinov2
```

启动脚本会自动设置它。

### 14.2 `xFormers is required for training`

训练环境缺少 xFormers，或 xFormers 与 PyTorch/CUDA 不匹配。优先使用官方 `conda.yaml`，或者按同一兼容矩阵重新安装三者。

### 14.3 CUDA out of memory

依次尝试：

1. 减小 `train.batch_size_per_gpu`；
2. 确认没有其他进程占显存；
3. 冒烟测试先使用 ViT-S/14；
4. 必要时减少 `crops.local_crops_number`；
5. 使用更多 GPU 不一定减少每卡显存，除非 FSDP 分片确实生效且配置适合。

### 14.4 训练很慢、GPU 利用率低

重点检查：

- 图片是否在网络盘；
- 是否有海量小文件随机读取；
- `num_workers` 是否合适；
- CPU 是否达到配额；
- GPU 是否周期性等待数据。

监控：

```bash
nvidia-smi dmon -s pucm
iostat -xz 1
pidstat -d -u 1
```

若 GPU 长期利用率低，可把数据放到本地 NVMe，或进一步改为 tar shard/LMDB/WebDataset。`ImageList` 解决的是目录扫描和 manifest 内存问题，不会消除底层小文件随机 I/O。

### 14.5 loss 下降就代表模型好吗

不是。SSL loss 主要用于确认优化过程稳定。最终应使用冻结特征的 k-NN、线性探测或自己的下游任务比较不同 checkpoint。

---

## 15. 推荐的实际顺序

严格按以下顺序执行：

1. 克隆并固定官方 commit；
2. 创建官方环境；
3. 安装 `ImageList`；
4. 运行 `check_environment.py`；
5. 运行 20 step smoke test；
6. 为真实数据生成 manifest；
7. 用真实数据跑 100–200 step；
8. 查看显存、GPU 利用率和秒/step；
9. 调整 batch size 与 workers；
10. 提交正式单卡或多卡任务；
11. 定期评价 teacher checkpoint；
12. 保留最终配置、日志、commit SHA 和环境版本。

---

## 16. 官方资料

- [Meta 官方 DINOv2 仓库](https://github.com/facebookresearch/dinov2)
- [官方训练说明](https://github.com/facebookresearch/dinov2#training)
- [官方默认 SSL 配置](https://github.com/facebookresearch/dinov2/blob/main/dinov2/configs/ssl_default_config.yaml)
- [官方训练循环](https://github.com/facebookresearch/dinov2/blob/main/dinov2/train/train.py)
- [官方数据 loader](https://github.com/facebookresearch/dinov2/blob/main/dinov2/data/loaders.py)
- [PyTorch torchrun 文档](https://docs.pytorch.org/docs/stable/elastic/run.html)

本套件代码采用 MIT License；Meta DINOv2 仓库和模型权重仍受其各自许可证约束。

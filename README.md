# cv_sjtu — ResNet-18 微调训练框架

ImageNet 预训练 ResNet-18 的分类训练框架，数据用 PACS（域泛化）或 torchvision 内置数据集。
配置是嵌套 dataclass（YAML + 命令行覆盖），训练/验证/checkpoint/TensorBoard 一应俱全。

## 环境

```bash
cd cv_sjtu
bash tools/assemble_large_files.sh   # 首次 clone 后必跑：重组装 >100MB 的分块大文件（模型权重、PACS parquet）
uv sync                              # 建 .venv 并安装依赖（默认就是 CUDA 版 torch/torchvision，cu128 索引）
```

默认配置面向有 GPU 的机器（torch/torchvision 走 `download.pytorch.org/whl/cu128`），
`uv sync` 完即可直接 CUDA 训练，无需任何切换。只有 CPU 的机器才把 `pyproject.toml`
里两处 URL 改成 `https://download.pytorch.org/whl/cpu` 再 `uv sync`。

仓库里 `data/`、`runs/`、`sd15/`、`res18/` 都随仓库分发；其中 4 个超过 GitHub
100MB 单文件限制的文件（`sd15/unet`、`sd15/text_encoder`、`sd15/vae` 的 safetensors
和 `data/pacs.parquet`）以 `*.partNN` 分块存储，`tools/assemble_large_files.sh`
重组装并校验 sha256。

## PACS（默认场景）

PACS = Photo / Art painting / Cartoon / Sketch，4 个域 × 7 类（dog、elephant、giraffe、
guitar、horse、house、person），共 9991 张图。框架按 **leave-one-domain-out** 跑：
在源域上训练、留出一个目标域只做测试。

```bash
# 1) 准备数据：从 HuggingFace 镜像 flwrlabs/pacs 下载并落成 <root>/<域>/<类别>/*.jpg
uv run cv-prepare-pacs --root data/pacs

# 2) 训练：photo + art_painting + cartoon 为源域，sketch 为留出域
uv run cv-train --config configs/pacs.yaml

# 3) 换一个留出域（源域要跟着改，命令行覆盖即可）
uv run cv-train --config configs/pacs.yaml \
    --set data.pacs_holdout=photo data.pacs_domains=art_painting,cartoon,sketch \
          train.output_dir=runs/pacs_photo

# 4) 评估 checkpoint（val 与留出域都会报）
uv run cv-eval runs/pacs_sketch/best.pt
```

已经有官方 PACS.zip 的话不用下载，解压成 `<root>/<域>/<类别>/*.jpg` 后把 `data.root` 指过去即可。

配置项（`data.*`）：

| 项 | 默认 | 含义 |
| --- | --- | --- |
| `pacs_domains` | `photo,art_painting,cartoon` | 源域，逗号分隔 |
| `pacs_holdout` | `sketch` | 留出的目标域；留空则不建测试集 |
| `val_fraction` | `0.1` | 从**每个**源域里切出的验证比例 |

划分与选择逻辑：

- 验证集从每个源域各切 `val_fraction`，所以每个源域在 train/val 里都有代表；种子固定，train/val 不重叠。
- `best.pt` 按 **val** top-1 选，`test_*`（留出域）只记录不参与选择，避免测试集泄漏。
- 留出域里出现源域没见过的类别会直接报错。
- `metrics.csv` / TensorBoard 里 `val_*` 与 `test_*` 分开；`summary.json` 里 `test_top1_at_best_val` 是最佳 val 那个 epoch 的留出域准确率。

## 其他数据集

`data.dataset` 可选：`pacs`、`cifar10`、`cifar100`、`stl10`、`svhn`、`flowers102`、`oxford_pets`、
`dtd`、`fgvc_aircraft`、`stanford_cars`、`food101`、`country211`、`fer2013`、`gtsrb`、
`caltech101`、`eurosat`、`sun397`、`imagefolder`。

- 有官方划分的直接用官方 train / val(test) 划分。
- 没有官方划分的（caltech101、eurosat、sun397）按 `data.val_fraction` 做带种子的随机划分。
- `imagefolder` 读本地 `root/<类别名>/*.jpg`。
- 首次运行自动下载到 `data.root`（注意：CIFAR 等从多伦多大学源下载，本机代理限速很慢；
  sun397 约 39GB）。

```bash
uv run cv-train --config configs/cifar10.yaml
uv run cv-train --config configs/cifar10.yaml --set train.epochs=10 optim.lr=0.005
uv run cv-train --help          # 列出全部配置项
```

中断后续训：`--set train.resume=auto`。

## 模型与本地预训练权重

模型在 `model:` 块里配（`configs/pacs.yaml`）：

```yaml
model:
  arch: resnet18        # ResNet 家族：resnet18/34/50/101/152、resnext50_32x4d、wide_resnet50_2
  pretrained: true      # true = 联网下载 ImageNet 权重到 ~/.cache/torch
  weights_path: ""      # 本地权重文件；设了就从本地读、完全不联网，优先于 pretrained
  num_classes: null     # null = 自动取数据集类数（PACS = 7）
  dropout: 0.0
  freeze_backbone: false   # 只训分类头
  freeze_epochs: 0         # 前 N 个 epoch 冻结 backbone，之后全量微调
```

从本地读权重（离线训练）：

```bash
uv run cv-train --config configs/pacs.yaml \
    --set model.weights_path=/home/brainpp/.cache/torch/hub/checkpoints/resnet18-f37072fd.pth
```

- 支持三种文件：torchvision 官方 ImageNet 权重（裸 state dict）、`{"state_dict": ...}` 包装、
  以及本框架自己存的 `best.pt` / `last.pt`（含 `model` 键）。
- 形状不匹配或模型里没有的键会被跳过并在日志里列出 —— 1000 类的 ImageNet 头不会覆盖你的新分类头，
  backbone 照常加载。日志形如 `local weights: ... | 100/102 tensors loaded, 2 missing, 2 skipped`。
- 一个键都没匹配上（架构对不上）会直接报错，不会静默从零训。
- 文件不存在时 `cv-train` 启动即报错，不会拖到训练中途。

## SD1.5 img2img 风格迁移（可选）

用 Stable Diffusion v1.5 把一批图片做 image-to-image（比如 photo → sketch 风格，
用来弥合域差/造增广数据）。本地权重、固定 prompt、固定负面 prompt、batch size 1、
种子策略可复现。

```bash
# 0) 一次性：装依赖 + 下载权重（约 4.3GB，只含 unet/vae/text_encoder/tokenizer/scheduler）
uv sync
bash tools/download_sd15.sh sd15
# 已经有本地权重的话不用下载，把 configs/i2i.yaml 里 model_path 改成你的本地目录即可

# 1) 冒烟：只跑前 4 张验证管线
uv run cv-i2i --config configs/i2i.yaml --limit 4

# 2) 全量后台跑（超参数都在 configs/i2i.yaml 里，默认就是 512×512、strength 0.25/0.45/0.65、
#    steps 30、guidance 7.5、bs 1）
nohup uv run cv-i2i --config configs/i2i.yaml > /dev/null 2>&1 &
tail -f data/pacs_sd15/i2i.log
```

超参数集中在 `configs/i2i.yaml`，优先级是 `I2IConfig` 默认值 < YAML < 命令行覆盖；
每次运行的实际快照存 `<output_root>/config.json`。其余行为约定：

- **输出布局**：`<output_root>/strength_0.25/<原相对路径>.png`（三个 strength 各一个子目录），
  PNG 无损；每个 strength 目录可直接当 `imagefolder` 的 root 用。
- **预处理**：短边缩放到 512 后中心裁剪成 512×512（保持长宽比，不拉伸）。
- **种子策略** `--seed-strategy`：
  - `per-image`（默认）：每张图的种子 = base_seed + md5(路径)，重跑结果完全一致，
    且同一张图的三个 strength 共用同一种子，strength 对比干净；
  - `fixed`：所有图都用 `--base-seed` 一个种子；
  - `random`：每次随机，种子记录在 manifest 里可复现。
- **断点续跑**：已存在的输出默认跳过（`--overwrite` 强制重生成），被杀后重跑同一命令即可。
- **产物**：`i2i.log`（含崩溃 traceback）、`config.json`（本次全部参数快照）、
  `manifest.csv`（每个输出文件的输入、strength、种子、耗时）。
- prompt / negative prompt 用 `--prompt`、`--negative-prompt` 覆盖；默认是 sketch 风格。
- fp16 只在 CUDA 上启用；CPU 上自动退回 fp32（会非常慢，只建议 `--limit` 冒烟）。

## 目录

```
src/cv_sjtu/
  config.py    嵌套 dataclass 配置：默认值 < YAML < --a.b VALUE < --set a.b=VALUE
  data.py      数据集注册表、增广、dataloader、PACS 划分
  pacs.py      PACS 域/类常量、目录扫描、PACSDataset、从 HF parquet 落盘
  models.py    预训练 ResNet + 新分类头、冻结/解冻、optimizer 分组、LR 调度
  engine.py    train_one_epoch / evaluate（top-1、top-5、逐类准确率）
  train.py     训练入口（checkpoint、CSV、TensorBoard、summary.json）
  evaluate.py  独立评估入口
  i2i.py       SD1.5 img2img 批量生成（本地权重、种子策略、manifest）
  utils.py     种子、checkpoint、CSV 日志、设备选择
configs/       pacs / cifar10 / flowers102 / smoke
tools/         download_sd15.sh（SD1.5 权重下载脚本）
tests/         不下载数据的快速测试
```

产物在 `runs/<exp>/`：`train.log`、`config.yaml`（本次配置快照）、`metrics.csv`、`tb/`、`last.pt`、`best.pt`、`summary.json`。

## 日志

框架自己写日志文件，不依赖你重定向终端：

- 训练：`runs/<exp>/train.log`（追加模式，带日期时间戳；每次启动打一行 `---- run started ... ----`）。
  崩溃或 Ctrl-C 会把完整 traceback 写进去（`training aborted`）。
- 评估：默认写在 checkpoint 同目录的 `eval.log`，可用 `--log-file` 改。
- 每个 epoch 的指标另存 `metrics.csv`；非续训时 CSV 会重置，不会混入上一次运行的行。
- 进度条（tqdm）只走 stderr，不进日志文件。所以后台跑可以直接丢掉终端输出：

```bash
cd cv_sjtu
nohup uv run cv-train --config configs/pacs.yaml > /dev/null 2>&1 &
tail -f runs/pacs_photo2sketch/train.log
```

## 常用配置

| 目标 | 配置 |
| --- | --- |
| 线性探测（只训头） | `model.freeze_backbone=true` |
| 先线性探测再全量微调 | `model.freeze_epochs=5`（前 5 个 epoch 冻结 backbone，BN 保持 eval） |
| 保守微调 | `optim.backbone_lr_mult=0.1`（backbone LR = 0.1 × head LR） |
| 数据少、容易过拟合 | `data.randaugment=true`、`model.dropout=0.2`、`optim.label_smoothing=0.1` |
| 快速试验 | `data.image_size=64~128`（预训练权重仍用 ImageNet mean/std） |
| 断点续训 | `train.resume=auto` |
| 混入生成数据（实验 C） | `data.gen_root=data/pacs_sd15/strength_0.25` + `data.gen_ratio=0.2`（训练集 20% 换成生成图，总量不变；生成图中来自 val 划分的源图自动排除，不会泄漏） |

## 实验 C：生成数据混入比例 × strength（9 个组合）

3 个 strength × 3 个混合比例（20%/60%/80%）共 9 个训练，配置在 `configs/experiment_c/`
（每个组合一个独立 yaml，自包含），结果在 `runs/pacs_photo2_sketch_C/strength_<S>/<pct>/`
（各自带 train.log、metrics.csv、summary.json）。混合只替换训练集构成（随机抽样、种子固定、
总量保持 1503），val 仍是纯真实 photo，sketch 留出域照旧只记录不选模型。

```bash
uv run cv-train --config configs/experiment_c/strength_0.25_20.yaml
uv run cv-train --config configs/experiment_c/strength_0.25_60.yaml
uv run cv-train --config configs/experiment_c/strength_0.25_80.yaml
uv run cv-train --config configs/experiment_c/strength_0.45_20.yaml
uv run cv-train --config configs/experiment_c/strength_0.45_60.yaml
uv run cv-train --config configs/experiment_c/strength_0.45_80.yaml
uv run cv-train --config configs/experiment_c/strength_0.65_20.yaml
uv run cv-train --config configs/experiment_c/strength_0.65_60.yaml
uv run cv-train --config configs/experiment_c/strength_0.65_80.yaml
```

后台跑就在每条前面套 `nohup ... > /dev/null 2>&1 &`；`tools/run_experiment_c.sh` 是
等价的顺序批跑脚本（可选）。

## CPU 上的速度

当前机器 8 核无 GPU。实测（ResNet-18、batch 64、num_workers 4）：

| 分辨率 | 训练吞吐 | 一个 PACS epoch（train 5456 + val 606 + test 3929） |
| --- | --- | --- |
| 224px | 约 37 img/s | 约 5 分钟（30 epoch ≈ 2.6 小时） |
| 64px | 约 275 img/s | 约 40 秒 |

想快速迭代就调小 `data.image_size`（64px 大约快 7 倍）或用 `train.max_train_batches` 截断。
有 GPU 时 `train.amp=true` 和 `data.pin_memory=true` 会自动生效。

## 测试

```bash
uv run pytest -q      # 不下载数据：配置解析、模型接线、训练/验证循环、PACS 划分、checkpoint
```

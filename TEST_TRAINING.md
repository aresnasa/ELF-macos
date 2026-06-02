# ELF 训练测试指南

## 1. 环境准备

```bash
# Apple Silicon (Metal)
pip install -r requirements-metal.txt

# TPU / GPU
pip install -r requirements.txt
```

验证 JAX 后端:

```bash
python -c "import jax; print(jax.devices()); print(jax.default_backend())"
```

- Metal 应输出 `MetalDevice` 和 `metal`
- TPU 应输出 `TpuDevice` 和 `tpu`
- GPU 应输出 `CudaDevice` 和 `gpu`

---

## 2. 快速冒烟测试 (Small Run)

用最小配置跑几个 step，确认整个 pipeline 能跑通:

```bash
cd src

python train.py \
  --config configs/training_configs/train_owt_ELF-B.yml \
  --config_override epochs=1 \
  --config_override global_batch_size=8 \
  --config_override log_freq=1 \
  --config_override save_freq=1 \
  --config_override eval_freq=1 \
  --config_override use_wandb=false \
  --config_override max_length=128
```

> 如果显存不够，继续减小 `global_batch_size` 或 `max_length`。

### 预期输出

- 正常启动后每 step 打印 loss: `step 1 | loss=... l2_loss=... ce_loss=...`
- 1 epoch 结束后保存 checkpoint 到 `outputs/elf_b-owt/`
- 无 OOM、无 NaN、无 shape mismatch 报错

---

## 3. 正式训练命令

### 3.1 无条件生成 (OpenWebText)

```bash
cd src

# ELF-B (105M)
python train.py --config configs/training_configs/train_owt_ELF-B.yml

# ELF-M (342M)
python train.py --config configs/training_configs/train_owt_ELF-M.yml

# ELF-L (652M)
python train.py --config configs/training_configs/train_owt_ELF-L.yml
```

### 3.2 机器翻译 (WMT14 De-En)

```bash
cd src

python train.py --config configs/training_configs/train_de-en_ELF-B.yml
```

### 3.3 摘要生成 (XSum)

```bash
cd src

python train.py --config configs/training_configs/train_xsum_ELF-B.yml
```

---

## 4. 运行时覆盖参数

所有 Config 字段都可通过 `--config_override` 覆盖，可多次使用:

```bash
python train.py \
  --config configs/training_configs/train_owt_ELF-B.yml \
  --config_override global_batch_size=64 \
  --config_override blr=0.0005 \
  --config_override optimizer=adamw \
  --config_override epochs=10 \
  --config_override use_wandb=false
```

常用覆盖项:

| 参数 | 说明 | 默认值 (ELF-B OWT) |
|------|------|---------------------|
| `global_batch_size` | 全局 batch size | 512 |
| `blr` | base learning rate | 0.001 |
| `optimizer` | `muon` 或 `adamw` | muon |
| `epochs` | 训练轮数 | 5 |
| `max_length` | 序列最大长度 | 1024 |
| `grad_accum_steps` | 梯度累积步数 | 1 |
| `latent_std` | 潜空间标准差 | 0.2 |
| `decoder_prob` | decoder 训练概率 | 0.2 |
| `self_cond_prob` | self-conditioning 概率 | 0.5 |
| `use_wandb` | 是否启用 WandB | true |
| `log_freq` | 日志打印频率 (steps) | 100 |
| `save_freq` | checkpoint 保存频率 (epochs) | 1 |
| `eval_freq` | 评估频率 (epochs) | 1 |

---

## 5. 断点续训

自动从 `output_dir` 中最新 checkpoint 恢复:

```bash
python train.py --config configs/training_configs/train_owt_ELF-B.yml
```

或指定 checkpoint:

```bash
python train.py \
  --config configs/training_configs/train_owt_ELF-B.yml \
  --config_override resume=outputs/elf_b-owt/checkpoint_1000
```

---

## 6. 评估 / 生成

```bash
cd src

# 无条件生成评估
python eval.py \
  --config configs/training_configs/train_owt_ELF-B.yml \
  --checkpoint_path outputs/elf_b-owt/checkpoint_latest

# 条件生成评估 (翻译/摘要)
python eval.py \
  --config configs/training_configs/train_de-en_ELF-B.yml \
  --checkpoint_path outputs/elf_b-de-en/checkpoint_latest
```

多 seed 评估:

```bash
python eval.py \
  --config configs/training_configs/train_owt_ELF-B.yml \
  --checkpoint_path outputs/elf_b-owt/checkpoint_latest \
  --seeds 42,123,456
```

---

## 7. 常见问题排查

| 问题 | 原因 | 解决 |
|------|------|------|
| OOM (显存不足) | batch size / max_length 太大 | 减小 `global_batch_size` 或 `max_length`，或增大 `grad_accum_steps` |
| NaN loss | 学习率过大 | 降低 `blr`，或换 `optimizer=adamw` |
| 数据加载慢 | 首次需从 HF 下载数据集 | 等待下载完成，或用本地路径 `data_path=/local/path` |
| T5 encoder 加载失败 | 需下载 `.pkl` 权重 | 确保网络通畅，会自动从 HF 下载 |
| Metal backend 报错 | jax-metal 版本不兼容 | 检查 `jax==0.4.38` 和 `jax-metal==0.1.1` |
| `pmap` 报错 | Metal 不支持多设备 pmap | 代码已做 Metal 兼容，确认用最新代码 |
| WandB 登录失败 | 未认证 | 运行 `wandb login` 或设 `use_wandb=false` |

---

## 8. 监控指标

训练过程关注以下指标:

- **total_loss**: 总损失 (L2 + CE 加权)
- **l2_loss**: Flow matching 速度预测损失 (越小越好)
- **ce_loss**: Decoder 交叉熵损失 (越小越好)

正常训练曲线:
- 前 100 steps: loss 快速下降
- 100-1000 steps: 稳定下降
- 之后: 缓慢收敛

如 loss 长期不降或震荡，检查学习率和 batch size。

```
# nanoGPT 唐诗生成器（个人复现版）
基于 nanoGPT 实现轻量级中文唐诗生成模型，完成从数据预处理、模型训练到文本生成的完整流程。

原项目：nanoGPT（已废弃，推荐使用 nanochat）
本次复现：使用中文唐诗数据集，训练字符级 GPT，自动生成古典风格诗词。

---

## 项目介绍
本项目使用 nanoGPT 框架，以唐诗文本为训练数据，训练一个小型 Transformer 语言模型，实现：
- 中文唐诗自动续写与生成
- 支持 GPU / CPU 训练
- 生成五言、七言风格诗句
- 完整可复现的实验流程

模型结构：6 层 Transformer + 6 头注意力 + 384 维词嵌入
训练数据：唐诗文本（tangshi.txt）
运行环境：Windows + CUDA GPU

---

## 环境安装
激活虚拟环境后安装依赖：
```bash
pip install torch numpy transformers datasets tiktoken wandb tqdm
```

------

## 快速开始（本次复现完整流程）

### 1. 数据预处理

1. 在 `data/` 下新建文件夹 `poemtext`
2. 将 `tangshi.txt` 放入 `data/poemtext/`
3. 运行预处理脚本生成训练二进制文件

运行

```
cd data/poemtext
python prepare.py
cd ../../
```

成功输出：

```
train has 28,965 tokens
val has 3,241 tokens
```

### 2. 模型训练

创建训练配置 `config/train_poemtext_char.py`，然后执行：

运行

```
python train.py config/train_poemtext_char.py --device=cuda --compile=False
```

CPU 训练（无 GPU）：

运行

```
python train.py config/train_poemtext_char.py --device=cpu --compile=False --eval_iters=20 --log_interval=1 --block_size=64 --batch_size=12 --n_layer=4 --n_head=4 --n_embd=128 --max_iters=2000 --lr_decay_iters=2000 --dropout=0.0
```

训练完成后模型保存在：

```
out-poemtext-char/ckpt.pt
```

### 3. 生成唐诗（采样）

GPU 采样（直接输出）：

运行

```
PYTHONIOENCODING=utf-8 python sample.py --out_dir=out-poemtext-char --device=cuda
```

生成并保存到文件：

运行

```
PYTHONIOENCODING=utf-8 python sample.py --out_dir=out-poemtext-char --device=cuda > tangshi_generated.txt
```

------

## 训练配置（本次使用）

python

运行

```
out_dir = 'out-poemtext-char'
eval_interval = 250
eval_iters = 200
log_interval = 10

always_save_checkpoint = False
dataset = 'poemtext'
gradient_accumulation_steps = 1
batch_size = 64
block_size = 256

n_layer = 6
n_head = 6
n_embd = 384
dropout = 0.2

learning_rate = 1e-3
max_iters = 5000
lr_decay_iters = 5000
min_lr = 1e-4
beta2 = 0.99
warmup_iters = 100
```

------

## 训练结果

- 初始损失：~10.7
- 最终训练损失：~1.97
- 模型学习到：唐诗句式、押韵、古典意象
- 训练时长：GPU 上约 3–5 分钟

------

## 常见问题与解决

1. **Unicode 编码错误**

   解决：采样前加 `PYTHONIOENCODING=utf-8`

2. **找不到 sample.py**

   解决：必须进入 `nanoGPT` 目录执行

3. **训练中断**

   解决：重新运行训练命令，自动从断点续训

------

## 致谢

- 原项目：nanoGPT by Andrej Karpathy
- 数据集：全唐诗公开语料
- 环境：Windows + CUDA GPU

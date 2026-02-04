# Dynamic_Merge_Transformer
问题: 现有token merging方法用固定heuristic（相似度/能量）决定merge，但重要性应该是任务相关的。
方案: 用轻量级Proxy网络学习task-specific merge策略。
目标: 证明learned > heuristic，同时减少计算量30%+。

# pipeline 
Input Tokens
    ↓
Embedding
    ↓
TransformerBlock 1
    ↓
Proxy 1: 预测merge probabilities
    ↓
Dynamic Merge (根据probabilities合并)
    ↓
TransformerBlock 2
    ↓
Proxy 2
    ↓
...
    ↓
Output

## Proxy网络
python输入: Transformer block输出 [batch, seq_len, d_model]
输出: Merge probabilities [batch, seq_len-1]

每对相邻tokens一个merge概率：
- p > 0.5 → merge
- p < 0.5 → keep

✅ 更直观：高概率=应该合并
✅ 简单：从n个tokens → merge → n-k个
✅ 可控：可以设threshold控制压缩率
proxy输入: [z1, z2, z3, z4]  # n tokens
Proxy输出: [0.8, 0.2, 0.7]   # n-1 个merge probabilities
          z1-z2  z2-z3  z3-z4

处理:
- p(z1,z2)=0.8 > 0.5 → merge → z12
- p(z2,z3)=0.2 < 0.5 → keep → z2 (但z2已被merge，跳过)
- p(z3,z4)=0.7 > 0.5 → merge → z34

结果: [z12, z34]  # 从4个→2个


# code structure:
dynamic_merge_final/
├── README.md              # 本文件
├── requirements.txt       # Python依赖
├── src/                   # 源代码
│   ├── model.py          # DynamicMergeTransformer + Proxy
│   ├── baselines.py      # Standard & Fixed Merge baselines
│   ├── train.py          # 训练脚本
│   ├── eval.py           # 评估脚本
│   └── visualize.py      # 可视化脚本
├── scripts/              # 辅助脚本
│   ├── prepare_data.py   # 下载WikiText-2
│   ├── test_all.py       # 测试所有组件
│   └── run.sh           # 一键运行实验
└── examples/             # 使用示例
    └── quick_start.py    # 快速开始示例

## 核心代码文件
1. src/model.py
    LightweightProxy: 预测merge概率的轻量级网络
    DynamicMergeTransformer: 主模型，带学习的merge策略
    count_parameters(): 统计参数量

2. src/baselines.py
    StandardTransformer: 标准Transformer（不做merge）
    FixedMergeTransformer: 基于相似度的固定merge

3. src/train.py
    训练所有类型的模型
    自动保存最佳checkpoint和训练日志

4. src/eval.py
    加载和对比多个模型
    计算参数量、FLOPs、Perplexity

5. src/visualize.py
    可视化merge patterns
    统计分析
    生成对比图表

## 脚本文件
1. scripts/prepare_data.py
    自动下载WikiText-2
    创建tiny dataset用于快速测试
2. scripts/test_all.py
    测试所有组件是否正常工作
    在运行实验前必须通过
3. scripts/run.sh
    一键运行完整实验流程
    包含数据准备、训练、评估、可视化

运行后会生成:
├── data/                        # 数据目录
│   ├── tiny/                   # 快速测试用的小数据集
│   │   ├── train.txt
│   │   └── val.txt
│   └── processed/              # 完整WikiText-2数据
│       ├── train.txt
│       ├── val.txt
│       └── test.txt
│
├── results/                     # 实验结果目录
│   ├── dynamic_merge/          # Dynamic Merge模型结果
│   │   ├── best.pt            # 最佳模型checkpoint
│   │   └── log.json           # 训练日志
│   ├── standard/               # Standard Transformer结果
│   └── fixed_merge/            # Fixed Merge结果
│
└── visualizations/              # 可视化结果目录
    ├── merge_pattern_1.png
    ├── merge_pattern_2.png
    ├── merge_comparison.png
    └── merge_statistics.png

pip install wandb
wandb login

🚀 快速开始（5分钟）
1. 安装依赖
pip install -r requirements.txt
2. 测试组件
python scripts/test_all.py
3. 运行快速实验
bash scripts/run.sh
这会训练2个模型各2 epochs（10-20分钟），然后对比结果。

note: 如果tokenization不能直接load:
# 配置Hugging Face国内镜像源（清华源，最新可用）
export HF_ENDPOINT=https://hf-mirror.com
# 执行你原来的加载命令，此时会走镜像源下载
python -c "from transformers import GPT2Tokenizer; GPT2Tokenizer.from_pretrained('gpt2')"

# 快速实验
### 下载数据（首次运行）
python scripts/prepare_data.py --create_tiny

### 训练Dynamic Merge
python src/train.py \
    --model_type dynamic_merge \
    --data_path data/tiny \
    --epochs 2 \
    --save_dir results/dynamic_merge

### 训练Standard baseline
python src/train.py \
    --model_type standard \
    --data_path data/tiny \
    --epochs 2 \
    --save_dir results/standard

# 完整训练
### 完整WikiText-2，10 epochs，2-4小时
python src/train.py \
    --model_type dynamic_merge \
    --data_path data/processed \
    --epochs 10 \
    --save_dir results/full_dynamic_merge

### 加入Fixed Merge baseline
python src/train.py \
    --model_type fixed_merge \
    --data_path data/processed \
    --epochs 10 \
    --save_dir results/fixed_merge

# Phase 3: 可视化分析
bashpython src/visualize.py \
    --checkpoint results/dynamic_merge/best.pt \
    --output_dir visualizations

# 对比结果
python src/eval.py \
    --checkpoints results/dynamic_merge/best.pt results/standard/best.pt \
    --names "Ours" "Standard"

# 快速实验
bash scripts/run.sh

# 完整训练
python src/train.py --data_path data/processed --epochs 10


## create env
conda create -n dynamic_merge python=3.9
conda activate dynamic_merge
pip install torch transformers matplotlib seaborn tqdm numpy prettytable

## prepare for data
python prepare_data.py --data_dir ./data --create_tiny
这会下载WikiText-2并创建tiny dataset用于快速测试。


如果Phase 1-2成功：
Byte-level - 对标MegaByte
Task-specific - 不同任务学不同patterns
Larger models - 12层768维


📚 参考文献
ToMe (ICLR 2023): Token Merging for Vision Transformers
DiffRate (ICCV 2023): Differentiable Token Compression
PITOME (NeurIPS 2024): Energy-based Token Merging
Funnel Transformer (NeurIPS 2020): Progressive Compression
#!/bin/bash

# Dynamic Symbol Transformer 完整实验
# 目标:
# 1. 比较merge proxy加入后减少多少FLOPs，同时保持精度
# 2. 可视化merge byte过程，观察merge内容是否合理
# 3. 对比Dynamic和Standard+MoD的计算图密度

set -e

echo "============================================"
echo "🚀 Dynamic Symbol Transformer Experiment"
echo "============================================"

# 配置
DATA_DIR="./data/processed/500M"
RESULTS_DIR="./results_500M"
VIS_DIR="./visualizations_500M"
EPOCHS=8
BATCH_SIZE=8
SEQ_LEN=1024

mkdir -p $DATA_DIR $RESULTS_DIR $VIS_DIR

# ============================================
# Step 1: 准备数据
# ============================================
echo ""
echo "Step 1: Preparing data..."
echo "----------------------------------------"

# python scripts/prepare_byte_data.py --data_dir $DATA_DIR --synthetic

# if [ "$1" == "--real" ]; then
#     echo "Preparing real WikiText data..."
#     python scripts/prepare_byte_data.py --data_dir $DATA_DIR --tiny
#     DATA_SUBDIR="$DATA_DIR/tiny"
# else
#     DATA_SUBDIR="$DATA_DIR/synthetic"
# fi

# python scripts/prepare_byte_data.py --data_dir $DATA_DIR
DATA_SUBDIR="$DATA_DIR"
# ============================================
# Step 2: 训练 Dynamic Merge + MoD
# ============================================
echo ""
echo "Step 2: Training Dynamic Merge + MoD..."
echo "----------------------------------------"

python src/train.py \
    --model_type dynamic \
    --data_path $DATA_SUBDIR \
    --save_dir $RESULTS_DIR/dynamic \
    --epochs $EPOCHS \
    --batch_size $BATCH_SIZE \
    --seq_length $SEQ_LEN \
    --temperature 1.0 \
    --capacity_factor 0.5

# ============================================
# Step 3: 训练 Standard Transformer (Baseline)
# ============================================
echo ""
echo "Step 3: Training Standard Transformer..."
echo "----------------------------------------"

python src/train.py \
    --model_type standard \
    --data_path $DATA_SUBDIR \
    --save_dir $RESULTS_DIR/standard \
    --epochs $EPOCHS \
    --batch_size $BATCH_SIZE \
    --seq_length $SEQ_LEN

# ============================================
# Step 4: 训练 Standard + MoD (用于对比计算密度)
# ============================================
echo ""
echo "Step 4: Training Standard + MoD..."
echo "----------------------------------------"

python src/train.py \
    --model_type standard_mod \
    --data_path $DATA_SUBDIR \
    --save_dir $RESULTS_DIR/standard_mod \
    --epochs $EPOCHS \
    --batch_size $BATCH_SIZE \
    --seq_length $SEQ_LEN \
    --capacity_factor 0.5

# ============================================
# Step 5: 评估和FLOPs对比
# ============================================
echo ""
echo "Step 5: Evaluating models..."
echo "----------------------------------------"

echo "--- Dynamic ---"
python src/eval.py \
    --model_type dynamic \
    --checkpoint $RESULTS_DIR/dynamic/best.pt \
    --data_path $DATA_SUBDIR \
    --output $RESULTS_DIR/dynamic/eval.json

echo ""
echo "--- Standard ---"
python src/eval.py \
    --model_type standard \
    --checkpoint $RESULTS_DIR/standard/best.pt \
    --data_path $DATA_SUBDIR \
    --output $RESULTS_DIR/standard/eval.json

echo ""
echo "--- Standard + MoD ---"
python src/eval.py \
    --model_type standard_mod \
    --checkpoint $RESULTS_DIR/standard_mod/best.pt \
    --data_path $DATA_SUBDIR \
    --output $RESULTS_DIR/standard_mod/eval.json

# ============================================
# Step 6: 可视化
# ============================================
echo ""
echo "Step 6: Generating visualizations..."
echo "----------------------------------------"

# 训练曲线对比
python src/visualize.py \
    --mode curves \
    --results_dir $RESULTS_DIR \
    --output_dir $VIS_DIR

# Merge pattern可视化
python src/visualize.py \
    --mode merge \
    --checkpoint $RESULTS_DIR/dynamic/best.pt \
    --data_path $DATA_SUBDIR \
    --output_dir $VIS_DIR

# Merge统计分析
python src/visualize.py \
    --mode statistics \
    --checkpoint $RESULTS_DIR/dynamic/best.pt \
    --data_path $DATA_SUBDIR \
    --output_dir $VIS_DIR

# MoD计算图对比
python src/visualize.py \
    --mode mod_compare \
    --checkpoint $RESULTS_DIR/dynamic/best.pt \
    --checkpoint_mod $RESULTS_DIR/standard_mod/best.pt \
    --data_path $DATA_SUBDIR \
    --output_dir $VIS_DIR

# ============================================
# 完成
# ============================================
echo ""
echo "============================================"
echo "✅ Experiment completed!"
echo "============================================"
echo ""
echo "Results:"
echo "  - Checkpoints: $RESULTS_DIR/"
echo "  - Visualizations: $VIS_DIR/"
echo ""
echo "Key outputs:"
echo "  - training_curves.png: 三个模型训练曲线对比"
echo "  - merge_pattern_*.png: Merge决策可视化"
echo "  - merge_statistics.png: Merge模式统计分析"
echo "  - mod_comparison.png: MoD计算密度对比"
echo "  - */eval.json: 各模型评估结果和FLOPs"
echo ""
echo "Expected findings:"
echo "  1. Dynamic PPL接近Standard (精度保持)"
echo "  2. Dynamic FLOPs < Standard+MoD < Standard"
echo "  3. Merge patterns: 重复字符/词更容易被合并"
echo "  4. Dynamic的MoD计算图比Standard+MoD更dense"
echo "============================================"

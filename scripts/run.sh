#!/bin/bash

echo "==========================================="
echo "Dynamic Merge Transformer - Quick Start"
echo "==========================================="

set -e

# 1. 准备数据
echo ""
echo "Step 1: Preparing data..."
python scripts/prepare_data.py --data_dir data --create_tiny

# 2. 训练Dynamic Merge
echo ""
echo "Step 2: Training Dynamic Merge (2 epochs)..."
python src/train.py \
    --model_type dynamic_merge \
    --data_path data/tiny \
    --epochs 2 \
    --save_dir results/dynamic_merge

# 3. 训练Standard baseline
echo ""
echo "Step 3: Training Standard Transformer (2 epochs)..."
python src/train.py \
    --model_type standard \
    --data_path data/tiny \
    --epochs 2 \
    --save_dir results/standard

# 4. 对比结果
echo ""
echo "Step 4: Comparing results..."
python src/eval.py \
    --checkpoints results/dynamic_merge/best.pt results/standard/best.pt \
    --names "Dynamic_Merge" "Standard"

# 5. 可视化
echo ""
echo "Step 5: Generating visualizations..."
python src/visualize.py \
    --checkpoint results/dynamic_merge/best.pt \
    --output_dir visualizations

echo ""
echo "==========================================="
echo "✅ Quick start completed!"
echo "==========================================="
echo ""
echo "Results:"
echo "  - Checkpoints: results/"
echo "  - Visualizations: visualizations/"
echo "  - Logs: results/*/log.json"
echo ""
echo "Next steps:"
echo "  1. Check visualizations/merge_pattern_*.png"
echo "  2. Compare training logs"
echo "  3. Run full training: python src/train.py --data_path data/processed --epochs 10"

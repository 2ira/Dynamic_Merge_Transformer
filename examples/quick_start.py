"""
快速开始示例 - 演示如何使用DynamicMergeTransformer
"""
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from src.model import DynamicMergeTransformer, count_parameters


def demo_basic_usage():
    """演示基本使用"""
    print("="*60)
    print("Demo: Basic Usage")
    print("="*60)
    
    # 1. 创建模型
    model = DynamicMergeTransformer(
        vocab_size=1000,
        d_model=128,
        n_layers=2,
        n_heads=4,
        use_proxy=True,
        merge_threshold=0.5,
    )
    
    # 2. 统计参数
    params = count_parameters(model)
    print(f"\nModel created!")
    print(f"  Parameters: {params['total_M']:.2f}M")
    
    # 3. 前向传播
    batch_size = 2
    seq_len = 16
    input_ids = torch.randint(0, 1000, (batch_size, seq_len))
    labels = torch.randint(0, 1000, (batch_size, seq_len))
    
    loss, logits = model(input_ids, labels)
    
    print(f"\nForward pass:")
    print(f"  Input: {input_ids.shape}")
    print(f"  Output: {logits.shape}")
    print(f"  Loss: {loss.item():.4f}")
    
    # 4. 获取merge信息
    model.eval()
    with torch.no_grad():
        loss, logits, merge_info = model(input_ids, return_merge_info=True)
    
    print(f"\nMerge info:")
    print(f"  Initial length: {merge_info['sequence_lengths'][0]}")
    print(f"  After layer 1: {merge_info['sequence_lengths'][1]}")
    print(f"  Compression: {merge_info['sequence_lengths'][-1] / merge_info['sequence_lengths'][0]:.2f}x")


def demo_comparison():
    """演示与baseline对比"""
    print("\n" + "="*60)
    print("Demo: Comparison with Baselines")
    print("="*60)
    
    from src.baselines import StandardTransformer
    
    config = {
        'vocab_size': 1000,
        'd_model': 128,
        'n_layers': 2,
        'n_heads': 4,
    }
    
    # Dynamic Merge
    model_dynamic = DynamicMergeTransformer(**config, use_proxy=True)
    params_dynamic = count_parameters(model_dynamic)
    flops_dynamic = model_dynamic.count_flops(seq_len=128)
    
    # Standard
    model_standard = StandardTransformer(**config)
    params_standard = count_parameters(model_standard)
    flops_standard = model_standard.count_flops(seq_len=128)
    
    print(f"\nDynamic Merge:")
    print(f"  Parameters: {params_dynamic['total_M']:.2f}M")
    print(f"  FLOPs: {flops_dynamic / 1e9:.3f}G")
    
    print(f"\nStandard Transformer:")
    print(f"  Parameters: {params_standard['total_M']:.2f}M")
    print(f"  FLOPs: {flops_standard / 1e9:.3f}G")
    
    print(f"\nReduction:")
    print(f"  Parameters: {(params_dynamic['total_M'] - params_standard['total_M']) / params_standard['total_M'] * 100:.1f}%")
    print(f"  FLOPs: {(1 - flops_dynamic / flops_standard) * 100:.1f}%")


def demo_training_loop():
    """演示训练循环（伪代码）"""
    print("\n" + "="*60)
    print("Demo: Training Loop (Pseudo Code)")
    print("="*60)
    
    code = """
# 创建模型
model = DynamicMergeTransformer(...)
optimizer = AdamW(model.parameters(), lr=3e-4)

# 训练循环
for epoch in range(num_epochs):
    for input_ids, labels in train_loader:
        # Forward
        loss, logits = model(input_ids, labels)
        
        # Backward
        optimizer.zero_grad()
        loss.backward()  # 梯度自动流过Proxy!
        optimizer.step()
    
    # 评估
    val_loss, val_ppl = evaluate(model, val_loader)
    print(f"Epoch {epoch}: Perplexity = {val_ppl:.2f}")
"""
    
    print(code)


if __name__ == '__main__':
    demo_basic_usage()
    demo_comparison()
    demo_training_loop()
    
    print("\n" + "="*60)
    print("✅ Demo completed!")
    print("="*60)
    print("\nNext steps:")
    print("  1. Run: python scripts/test_all.py")
    print("  2. Run: bash scripts/run.sh")
    print("  3. Check: results/ and visualizations/")

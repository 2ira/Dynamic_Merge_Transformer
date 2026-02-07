"""
评估脚本 - 包含FLOPs对比和详细metrics
"""
import torch
import argparse
from pathlib import Path
import numpy as np
import json
import math

# 从train导入新的数据集类
from train import OptimizedByteDataset

def evaluate(model, loader, device, model_type='standard'):
    """评估模型"""
    model.eval()
    total_loss = 0
    total_tokens = 0
    merge_ratios = []
    seq_lens_log = []
    
    with torch.no_grad():
        for input_ids, labels in loader:
            input_ids = input_ids.to(device)
            labels = labels.to(device)
            
            # 计算non-padding tokens
            # 注意：这里假设PAD_TOKEN=256，需要根据实际模型调整
            mask = (labels != 256).float()  # PAD_TOKEN
            n_tokens = mask.sum().item()
            
            if model_type == 'dynamic':
                # 动态模型可能返回多个值
                outputs = model(input_ids, labels)
                
                # 解析返回值
                if isinstance(outputs, tuple):
                    if len(outputs) == 3:
                        loss, logits, merge_info = outputs
                    elif len(outputs) == 2:
                        loss, logits = outputs
                        merge_info = None
                    else:
                        loss = outputs[0] if len(outputs) > 0 else outputs
                        logits = None
                        merge_info = None
                else:
                    loss = outputs
                    logits = None
                    merge_info = None
                
                # 记录merge信息
                if merge_info and isinstance(merge_info, dict):
                    if 'merge_probs' in merge_info and merge_info['merge_probs']:
                        for probs in merge_info['merge_probs']:
                            if isinstance(probs, torch.Tensor):
                                merge_ratios.append((probs > 0.5).float().mean().item())
                    
                    if 'seq_lens' in merge_info:
                        seq_lens_log.append(merge_info['seq_lens'])
            else:
                # 标准模型
                outputs = model(input_ids, labels)
                if isinstance(outputs, tuple):
                    loss = outputs[0]
                else:
                    loss = outputs
            
            total_loss += loss.item() * n_tokens
            total_tokens += n_tokens
    
    avg_loss = total_loss / total_tokens if total_tokens > 0 else float('inf')
    ppl = math.exp(min(avg_loss, 20))
    
    results = {
        'loss': avg_loss,
        'ppl': ppl,
    }
    
    if merge_ratios:
        results['avg_merge_ratio'] = np.mean(merge_ratios)
        if seq_lens_log:
            results['seq_lens'] = seq_lens_log[-1]
    
    return results


def compute_flops_comparison(seq_len, d_model=512, n_layers=6, 
                             merge_ratio=0.3, capacity_factor=0.5):
    """
    计算不同模型的FLOPs对比
    """
    # Standard Transformer
    standard_flops = 0
    for _ in range(n_layers):
        attn = 2 * seq_len * seq_len * d_model
        ffn = 2 * seq_len * d_model * (4 * d_model)
        standard_flops += attn + ffn
    
    # Standard + MoD
    mod_flops = 0
    for i in range(n_layers):
        attn = 2 * seq_len * seq_len * d_model
        ffn = 2 * seq_len * d_model * (4 * d_model)
        mod_flops += attn + ffn
        
        if i < n_layers - 1:
            # MoD block processes fewer tokens
            mod_k = int(seq_len * capacity_factor)
            mod_attn = 2 * mod_k * mod_k * d_model
            mod_ffn = 2 * mod_k * d_model * (4 * d_model)
            mod_flops += mod_attn + mod_ffn
    
    # Dynamic Merge + MoD
    dynamic_flops = 0
    curr_len = seq_len
    for i in range(n_layers):
        attn = 2 * curr_len * curr_len * d_model
        ffn = 2 * curr_len * d_model * (4 * d_model)
        dynamic_flops += attn + ffn
        
        if i < n_layers - 1:
            # After merge
            curr_len = int(curr_len * (1 - merge_ratio))
            curr_len = max(curr_len, 1)
            
            # MoD on compressed sequence
            mod_k = int(curr_len * capacity_factor)
            mod_attn = 2 * mod_k * mod_k * d_model
            mod_ffn = 2 * mod_k * d_model * (4 * d_model)
            dynamic_flops += mod_attn + mod_ffn
    
    return {
        'standard': standard_flops,
        'standard_mod': mod_flops,
        'dynamic': dynamic_flops,
        'reduction_vs_standard': 1 - dynamic_flops / standard_flops if standard_flops > 0 else 0,
        'reduction_vs_mod': 1 - dynamic_flops / mod_flops if mod_flops > 0 else 0,
    }


def main(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # 导入模型
    from model import (
        DynamicMergeTransformer, 
        StandardTransformer,
        StandardTransformerWithMoD
    )
    
    # Data - 使用新的数据集类
    data_dir = Path(args.data_path)
    
    if (data_dir / 'validation.npy').exists():
        val_data = OptimizedByteDataset(str(data_dir / 'validation.npy'), args.seq_length)
    elif (data_dir / 'val.npy').exists():
        val_data = OptimizedByteDataset(str(data_dir / 'val.npy'), args.seq_length)
    else:
        print(f"Error: No validation data found in {data_dir}")
        return
    
    val_loader = torch.utils.data.DataLoader(
        val_data, 
        batch_size=args.batch_size,
        num_workers=4,
        pin_memory=True
    )
    print(f"Val samples: {len(val_data)}")

    # Model
    model_kwargs = {
        'd_model': args.d_model,
        'n_layers': args.n_layers,
        'n_heads': args.n_heads,
        'dropout': args.dropout,
    }
    
    if args.model_type == 'dynamic':
        model = DynamicMergeTransformer(
            **model_kwargs,
            temperature=args.temperature,
            capacity_factor=args.capacity_factor
        )
    elif args.model_type == 'standard_mod':
        model = StandardTransformerWithMoD(
            **model_kwargs,
            capacity_factor=args.capacity_factor
        )
    else:
        model = StandardTransformer(**model_kwargs)

    # Load checkpoint
    print(f"Loading checkpoint from {args.checkpoint}")
    checkpoint = torch.load(args.checkpoint, map_location=device)
    
    # 处理可能的数据并行包装
    if isinstance(checkpoint, dict):
        if 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
        elif 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
        else:
            state_dict = checkpoint
    else:
        state_dict = checkpoint
    
    # 移除"module."前缀（如果使用了DataParallel）
    if any(key.startswith('module.') for key in state_dict.keys()):
        state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
    
    model.load_state_dict(state_dict, strict=False)
    model.to(device)
    
    # 计算参数数量
    def count_params(model):
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"Model: {args.model_type}, Parameters: {count_params(model):,}")

    # Evaluate
    results = evaluate(model, val_loader, device, args.model_type)
    
    print(f"\n{'='*50}")
    print(f"Evaluation Results")
    print(f"{'='*50}")
    print(f"  Val Loss: {results['loss']:.4f}")
    print(f"  Val PPL:  {results['ppl']:.2f}")
    
    if 'avg_merge_ratio' in results:
        print(f"  Avg Merge Ratio: {results['avg_merge_ratio']:.2%}")
        if 'seq_lens' in results:
            print(f"  Seq Lengths: {results['seq_lens']}")
    
    # FLOPs comparison
    flops = compute_flops_comparison(
        args.seq_length,
        d_model=args.d_model,
        n_layers=args.n_layers,
        merge_ratio=results.get('avg_merge_ratio', 0.3),
        capacity_factor=args.capacity_factor
    )
    
    print(f"\n{'='*50}")
    print(f"FLOPs Comparison (seq_len={args.seq_length})")
    print(f"{'='*50}")
    print(f"  Standard:     {flops['standard']:>15,}")
    print(f"  Standard+MoD: {flops['standard_mod']:>15,}")
    print(f"  Dynamic+MoD:  {flops['dynamic']:>15,}")
    print(f"\n  Reduction vs Standard: {flops['reduction_vs_standard']:.1%}")
    print(f"  Reduction vs Std+MoD:  {flops['reduction_vs_mod']:.1%}")
    
    # Save results
    if args.output:
        output = {
            'model_type': args.model_type,
            'checkpoint': str(args.checkpoint),
            'config': {
                'd_model': args.d_model,
                'n_layers': args.n_layers,
                'n_heads': args.n_heads,
                'seq_length': args.seq_length,
                'capacity_factor': args.capacity_factor,
                'temperature': args.temperature if args.model_type == 'dynamic' else None,
            },
            'results': results,
            'flops': flops,
        }
        with open(args.output, 'w') as f:
            json.dump(output, f, indent=2)
        print(f"\nResults saved to {args.output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_type', type=str, required=True,
                       choices=['dynamic', 'standard', 'standard_mod'])
    parser.add_argument('--data_path', type=str, default='./data/processed_50M')
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--seq_length', type=int, default=256)
    parser.add_argument('--batch_size', type=int, default=32)
    
    # 模型配置
    parser.add_argument('--d_model', type=int, default=512)
    parser.add_argument('--n_layers', type=int, default=6)
    parser.add_argument('--n_heads', type=int, default=8)
    parser.add_argument('--dropout', type=float, default=0.1)
    parser.add_argument('--temperature', type=float, default=1.0)
    parser.add_argument('--capacity_factor', type=float, default=0.5)
    
    parser.add_argument('--output', type=str, default=None,
                       help='Output JSON file for results')
    args = parser.parse_args()
    main(args)
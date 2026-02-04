"""
评估脚本 - 包含FLOPs对比和详细metrics
"""
import torch
import argparse
from pathlib import Path
import numpy as np
import json

from model import (
    DynamicMergeTransformer, 
    StandardTransformer,
    StandardTransformerWithMoD,
    PAD_TOKEN
)
from train import ByteDataset
from torch.utils.data import DataLoader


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
            mask = (labels != PAD_TOKEN).float()
            n_tokens = mask.sum().item()
            
            if model_type == 'dynamic':
                loss, logits, merge_info = model(
                    input_ids, labels, 
                    return_merge_info=True
                )
                # 记录merge信息
                if merge_info['merge_probs']:
                    for probs in merge_info['merge_probs']:
                        merge_ratios.append((probs > 0.5).float().mean().item())
                seq_lens_log.append(merge_info['seq_lens'])
            else:
                loss, _ = model(input_ids, labels)
            
            total_loss += loss.item() * n_tokens
            total_tokens += n_tokens
    
    avg_loss = total_loss / total_tokens
    ppl = np.exp(min(avg_loss, 20))
    
    results = {
        'loss': avg_loss,
        'ppl': ppl,
    }
    
    if merge_ratios:
        results['avg_merge_ratio'] = np.mean(merge_ratios)
        results['seq_lens'] = seq_lens_log[-1] if seq_lens_log else []
    
    return results


def compute_flops_comparison(seq_len, d_model=256, n_layers=4, 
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
        'reduction_vs_standard': 1 - dynamic_flops / standard_flops,
        'reduction_vs_mod': 1 - dynamic_flops / mod_flops,
    }


def main(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Data
    val_data = ByteDataset(Path(args.data_path) / 'validation.pt', args.seq_length)
    val_loader = DataLoader(val_data, batch_size=args.batch_size)
    print(f"Val samples: {len(val_data)}")

    # Model
    model_kwargs = {
        'd_model': 256,
        'n_layers': 4,
        'n_heads': 4,
    }
    
    if args.model_type == 'dynamic':
        model = DynamicMergeTransformer(**model_kwargs)
    elif args.model_type == 'standard_mod':
        model = StandardTransformerWithMoD(**model_kwargs)
    else:
        model = StandardTransformer(**model_kwargs)

    # Load checkpoint
    checkpoint = torch.load(args.checkpoint, map_location=device)
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    
    model.to(device)
    print(f"Model: {args.model_type}, Params: {model.count_params():,}")

    # Evaluate
    results = evaluate(model, val_loader, device, args.model_type)
    
    print(f"\n{'='*50}")
    print(f"Evaluation Results")
    print(f"{'='*50}")
    print(f"  Val Loss: {results['loss']:.4f}")
    print(f"  Val PPL:  {results['ppl']:.2f}")
    
    if 'avg_merge_ratio' in results:
        print(f"  Avg Merge Ratio: {results['avg_merge_ratio']:.2%}")
        print(f"  Seq Lengths: {results['seq_lens']}")
    
    # FLOPs comparison
    flops = compute_flops_comparison(
        args.seq_length,
        merge_ratio=results.get('avg_merge_ratio', 0.3)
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
    parser.add_argument('--data_path', type=str, default='data/tiny')
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--seq_length', type=int, default=128)
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--output', type=str, default=None,
                       help='Output JSON file for results')
    args = parser.parse_args()
    main(args)

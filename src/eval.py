"""
评估和对比脚本
"""
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from prettytable import PrettyTable
import argparse
from pathlib import Path

from src.model import DynamicMergeTransformer, count_parameters
from src.baselines import StandardTransformer, FixedMergeTransformer


def load_model(checkpoint_path, device='cuda'):
    """加载模型"""
    checkpoint = torch.load(checkpoint_path, map_location=device)
    args = argparse.Namespace(**checkpoint['args'])
    
    if args.model_type == 'dynamic_merge':
        model = DynamicMergeTransformer(
            vocab_size=args.vocab_size,
            d_model=args.d_model,
            n_layers=args.n_layers,
            n_heads=args.n_heads,
            use_proxy=True,
            merge_threshold=args.merge_threshold,
        )
    elif args.model_type == 'standard':
        model = StandardTransformer(
            vocab_size=args.vocab_size,
            d_model=args.d_model,
            n_layers=args.n_layers,
            n_heads=args.n_heads,
        )
    elif args.model_type == 'fixed_merge':
        model = FixedMergeTransformer(
            vocab_size=args.vocab_size,
            d_model=args.d_model,
            n_layers=args.n_layers,
            n_heads=args.n_heads,
            merge_ratio=args.merge_ratio,
        )
    
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    return model, args


def main(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 加载所有模型
    models = {}
    for name, checkpoint_path in zip(args.names, args.checkpoints):
        print(f"Loading {name}...")
        model, model_args = load_model(checkpoint_path, device)
        models[name] = (model, model_args)
    
    # 对比表格
    table = PrettyTable()
    table.field_names = ["Metric"] + args.names
    
    # 参数量
    params_row = ["Parameters (M)"]
    for name in args.names:
        model, _ = models[name]
        params = count_parameters(model)
        params_row.append(f"{params['total_M']:.2f}")
    table.add_row(params_row)
    
    # FLOPs
    flops_row = ["FLOPs (G)"]
    for name in args.names:
        model, model_args = models[name]
        flops = model.count_flops(128)
        flops_row.append(f"{flops / 1e9:.2f}")
    table.add_row(flops_row)
    
    # 从训练日志读取最佳perplexity
    ppl_row = ["Best Perplexity"]
    for name, checkpoint_path in zip(args.names, args.checkpoints):
        log_path = Path(checkpoint_path).parent / 'log.json'
        if log_path.exists():
            import json
            with open(log_path) as f:
                log = json.load(f)
            best_ppl = min([entry['val_perplexity'] for entry in log])
            ppl_row.append(f"{best_ppl:.2f}")
        else:
            ppl_row.append("N/A")
    table.add_row(ppl_row)
    
    print("\n" + "="*60)
    print("Model Comparison")
    print("="*60)
    print(table)
    
    # 相对改进
    if len(args.names) >= 2:
        print("\n" + "="*60)
        print(f"Relative Improvements ({args.names[0]} vs {args.names[1]})")
        print("="*60)
        
        model1, _ = models[args.names[0]]
        model2, _ = models[args.names[1]]
        
        flops1 = model1.count_flops(128)
        flops2 = model2.count_flops(128)
        flops_reduction = (1 - flops1 / flops2) * 100
        print(f"FLOPs Reduction: {flops_reduction:.1f}%")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoints', nargs='+', required=True,
                       help='Checkpoint paths')
    parser.add_argument('--names', nargs='+', required=True,
                       help='Model names')
    
    args = parser.parse_args()
    
    if len(args.checkpoints) != len(args.names):
        print("Error: Number of checkpoints must match number of names")
        exit(1)
    
    main(args)

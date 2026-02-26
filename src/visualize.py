"""
可视化脚本
1. Merge pattern可视化 - 观察merge的内容是否合理
2. MoD计算图对比 - 观察merge是否使计算更dense
3. 训练曲线对比
"""

import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import numpy as np
from pathlib import Path
import json
import argparse

from model import (
    DynamicMergeTransformer, 
    StandardTransformer,
    StandardTransformerWithMoD,
    PAD_TOKEN, BOS_TOKEN, EOS_TOKEN
)
from train import ByteDataset
from torch.utils.data import DataLoader


def byte_to_char(byte_val):
    """将byte值转换为可显示的字符"""
    if byte_val == PAD_TOKEN:
        return '▫'  # PAD
    elif byte_val == BOS_TOKEN:
        return '◀'  # BOS
    elif byte_val == EOS_TOKEN:
        return '▶'  # EOS
    elif 32 <= byte_val <= 126:
        return chr(byte_val)
    else:
        return '·'  # 不可打印字符


def decode_bytes(byte_seq):
    """将byte序列解码为字符串"""
    chars = [byte_to_char(b) for b in byte_seq if b != PAD_TOKEN]
    return ''.join(chars)


class MergeVisualizer:
    """Merge模式可视化器"""
    
    def __init__(self, model, device='cuda'):
        self.model = model
        self.device = device
        self.model.eval()
    
    @torch.no_grad()
    def visualize_merge_pattern(self, input_ids, save_path=None, title=None):
        """
        可视化单个序列的merge模式
        显示每层的merge决策
        """
        input_ids = input_ids.to(self.device)
        _, _, merge_info = self.model(input_ids, return_merge_info=True)
        
        # 获取token字符串
        tokens = input_ids[0].cpu().tolist()
        # 只显示非PAD部分
        non_pad_len = sum(1 for t in tokens if t != PAD_TOKEN)
        tokens = tokens[:min(non_pad_len, 50)]  # 最多显示50个
        token_strs = [byte_to_char(t) for t in tokens]
        
        merge_probs = merge_info.get('merge_probs', [])
        seq_lens = merge_info.get('seq_lens', [])
        
        if not merge_probs:
            print("No merge info available")
            return
        
        n_layers = len(merge_probs)
        fig, axes = plt.subplots(n_layers, 1, figsize=(16, 2.5 * n_layers))
        
        if n_layers == 1:
            axes = [axes]
        
        for layer_idx, (ax, probs) in enumerate(zip(axes, merge_probs)):
            probs = probs[0].numpy()  # [L-1]
            
            # 只显示有效部分
            display_len = min(len(probs), len(tokens) - 1)
            probs = probs[:display_len]
            
            # 绘制热力图
            probs_2d = probs.reshape(1, -1)
            im = ax.imshow(probs_2d, cmap='RdYlGn', aspect='auto', vmin=0, vmax=1)
            
            # X轴标签: token对
            if layer_idx == 0:
                pair_labels = [f"{token_strs[i]}|{token_strs[i+1]}" 
                              for i in range(display_len)]
                ax.set_xticks(range(len(pair_labels)))
                ax.set_xticklabels(pair_labels, rotation=45, ha='right', fontsize=8)
            else:
                ax.set_xticks(range(len(probs)))
                ax.set_xticklabels([f"P{i}" for i in range(len(probs))], 
                                   rotation=45, ha='right', fontsize=7)
            
            ax.set_yticks([])
            
            # 显示序列长度变化
            if layer_idx < len(seq_lens) - 1:
                len_info = f"L{layer_idx+1}: {seq_lens[layer_idx]}→{seq_lens[layer_idx+1]}"
            else:
                len_info = f"L{layer_idx+1}"
            ax.set_ylabel(len_info, fontsize=10, fontweight='bold')
            
            plt.colorbar(im, ax=ax, fraction=0.02, pad=0.04)
            
            # 标注概率值
            for i, val in enumerate(probs):
                color = 'white' if val > 0.5 else 'black'
                ax.text(i, 0, f'{val:.1f}', ha='center', va='center', 
                       color=color, fontsize=6, fontweight='bold')
        
        # 标题
        if title:
            plt.suptitle(title, fontsize=12, fontweight='bold')
        else:
            text = decode_bytes(tokens[:30])
            plt.suptitle(f'Merge Pattern: "{text}..."', fontsize=10)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Saved to {save_path}")
        else:
            plt.show()
        
        plt.close()
        return merge_probs, seq_lens
    
    @torch.no_grad()
    def visualize_mod_comparison(self, input_ids, model_mod, save_path=None):
        """
        对比Dynamic模型和Standard+MoD的计算图
        观察merge是否使MoD计算更dense
        """
        input_ids = input_ids.to(self.device)
        
        # 获取Dynamic模型的router logits
        _, _, dynamic_info = self.model(input_ids, return_merge_info=True)
        
        # 获取Standard+MoD的router logits
        model_mod.eval()
        model_mod.to(self.device)
        _, _, mod_info = model_mod(input_ids, return_merge_info=True)
        
        dynamic_routers = dynamic_info.get('router_logits', [])
        mod_routers = mod_info.get('router_logits', [])
        dynamic_seq_lens = dynamic_info.get('seq_lens', [])
        
        if not dynamic_routers or not mod_routers:
            print("No router info available")
            return
        
        n_layers = min(len(dynamic_routers), len(mod_routers))
        fig, axes = plt.subplots(n_layers, 2, figsize=(16, 3 * n_layers))
        
        for layer_idx in range(n_layers):
            # Dynamic model router scores
            ax = axes[layer_idx, 0] if n_layers > 1 else axes[0]
            dyn_scores = dynamic_routers[layer_idx][0].squeeze().numpy()
            
            # 计算被选中的比例 (score > 0 means more likely to be selected)
            dyn_selected = (dyn_scores > np.median(dyn_scores)).astype(float)
            
            ax.bar(range(len(dyn_scores)), dyn_scores.flatten(), alpha=0.7, color='steelblue')
            ax.axhline(y=np.median(dyn_scores), color='red', linestyle='--', alpha=0.5)
            
            seq_len_info = f"(L={dynamic_seq_lens[layer_idx+1]})" if layer_idx+1 < len(dynamic_seq_lens) else ""
            ax.set_title(f'Dynamic L{layer_idx+1} {seq_len_info}\nDensity: {dyn_selected.mean():.1%}', 
                        fontsize=10)
            ax.set_xlabel('Token Position')
            ax.set_ylabel('Router Score')
            ax.grid(alpha=0.3)
            
            # Standard+MoD router scores
            ax = axes[layer_idx, 1] if n_layers > 1 else axes[1]
            mod_scores = mod_routers[layer_idx][0].squeeze().numpy()
            
            mod_selected = (mod_scores > np.median(mod_scores)).astype(float)
            
            ax.bar(range(len(mod_scores)), mod_scores.flatten(), alpha=0.7, color='coral')
            ax.axhline(y=np.median(mod_scores), color='red', linestyle='--', alpha=0.5)
            ax.set_title(f'Standard+MoD L{layer_idx+1}\nDensity: {mod_selected.mean():.1%}', 
                        fontsize=10)
            ax.set_xlabel('Token Position')
            ax.set_ylabel('Router Score')
            ax.grid(alpha=0.3)
        
        plt.suptitle('MoD Router Comparison: Dynamic vs Standard+MoD\n'
                    '(Higher density = more uniform computation)', 
                    fontsize=12, fontweight='bold')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Saved to {save_path}")
        else:
            plt.show()
        
        plt.close()
    
    @torch.no_grad()
    def analyze_merge_statistics(self, dataloader, n_samples=50, save_path=None):
        """统计分析merge模式"""
        all_probs = []
        all_merge_counts = []
        seq_lens_history = []
        
        for batch_idx, (input_ids, _) in enumerate(dataloader):
            if batch_idx >= n_samples:
                break
            
            input_ids = input_ids.to(self.device)
            _, _, merge_info = self.model(input_ids, return_merge_info=True)
            
            merge_probs = merge_info.get('merge_probs', [])
            seq_lens = merge_info.get('seq_lens', [])
            
            for probs in merge_probs:
                all_probs.extend(probs.numpy().flatten())
                all_merge_counts.append((probs > 0.5).float().mean().item())
            
            if seq_lens:
                seq_lens_history.append(seq_lens)
        
        if not all_probs:
            print("No merge data collected")
            return
        
        # 绘制统计图
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        
        # 1. Merge概率分布
        ax = axes[0, 0]
        ax.hist(all_probs, bins=30, alpha=0.7, color='steelblue', edgecolor='white')
        ax.axvline(x=0.5, color='red', linestyle='--', label='Threshold')
        ax.set_xlabel('Merge Probability')
        ax.set_ylabel('Count')
        ax.set_title('Distribution of Merge Probabilities')
        ax.legend()
        ax.grid(alpha=0.3)
        
        # 2. Merge ratio随batch变化
        ax = axes[0, 1]
        ax.plot(all_merge_counts, alpha=0.7, color='steelblue')
        ax.axhline(y=np.mean(all_merge_counts), color='red', linestyle='--',
                  label=f'Mean: {np.mean(all_merge_counts):.2%}')
        ax.set_xlabel('Layer (across batches)')
        ax.set_ylabel('Merge Ratio')
        ax.set_title('Merge Ratio Over Training Samples')
        ax.legend()
        ax.grid(alpha=0.3)
        
        # 3. 序列长度压缩
        ax = axes[1, 0]
        if seq_lens_history:
            avg_lens = np.mean(seq_lens_history, axis=0)
            layers = range(len(avg_lens))
            ax.plot(layers, avg_lens, marker='o', linewidth=2, markersize=8)
            ax.set_xlabel('Layer')
            ax.set_ylabel('Sequence Length')
            ax.set_title('Sequence Compression Through Layers')
            ax.grid(alpha=0.3)
            
            # 添加压缩比例标注
            for i, (l, v) in enumerate(zip(layers, avg_lens)):
                if i > 0:
                    ratio = v / avg_lens[i-1]
                    ax.annotate(f'{ratio:.0%}', (l, v), textcoords="offset points",
                               xytext=(0, 10), ha='center', fontsize=8)
        
        # 4. 统计摘要
        ax = axes[1, 1]
        ax.axis('off')
        
        stats_text = f"""
        Merge Statistics Summary
        ========================
        
        Total samples analyzed: {n_samples}
        
        Merge Probability:
          Mean: {np.mean(all_probs):.3f}
          Std:  {np.std(all_probs):.3f}
          
        Merge Ratio (prob > 0.5):
          Mean: {np.mean(all_merge_counts):.1%}
          Min:  {np.min(all_merge_counts):.1%}
          Max:  {np.max(all_merge_counts):.1%}
          
        Compression:
          Initial: {seq_lens_history[0][0] if seq_lens_history else 'N/A'}
          Final:   {seq_lens_history[0][-1] if seq_lens_history else 'N/A'}
          Ratio:   {seq_lens_history[0][-1]/seq_lens_history[0][0]:.1%} if seq_lens_history else 'N/A'
        """
        ax.text(0.1, 0.9, stats_text, transform=ax.transAxes, 
               fontsize=10, verticalalignment='top', fontfamily='monospace')
        
        plt.suptitle('Merge Pattern Analysis', fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Saved to {save_path}")
        else:
            plt.show()
        
        plt.close()


def compare_training_curves(results_dir, save_path=None):
    """对比不同模型的训练曲线"""
    results_dir = Path(results_dir)
    
    models = {
        'dynamic': 'Dynamic Merge + MoD',
        'standard': 'Standard',
        'standard_mod': 'Standard + MoD'
    }
    colors = {'dynamic': 'steelblue', 'standard': 'forestgreen', 'standard_mod': 'coral'}
    
    all_data = {}
    
    for model_name in models:
        log_path = results_dir / model_name / 'log.json'
        if log_path.exists():
            with open(log_path, 'r') as f:
                all_data[model_name] = json.load(f)
    
    if not all_data:
        print("No training logs found!")
        return
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    # 1. Training Loss
    ax = axes[0]
    for model_name, data in all_data.items():
        epochs = [d['epoch'] for d in data]
        train_losses = [d['train_loss'] for d in data]
        ax.plot(epochs, train_losses, marker='o', label=models[model_name],
               color=colors[model_name], linewidth=2, markersize=5)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Train Loss')
    ax.set_title('Training Loss')
    ax.legend()
    ax.grid(alpha=0.3)
    
    # 2. Validation PPL
    ax = axes[1]
    for model_name, data in all_data.items():
        epochs = [d['epoch'] for d in data]
        val_ppls = [d['val_ppl'] for d in data]
        ax.plot(epochs, val_ppls, marker='o', label=models[model_name],
               color=colors[model_name], linewidth=2, markersize=5)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Validation PPL')
    ax.set_title('Validation Perplexity')
    ax.legend()
    ax.grid(alpha=0.3)
    
    # 3. Final Results Bar Chart
    ax = axes[2]
    final_ppls = []
    labels = []
    bar_colors = []
    
    for model_name in models:
        if model_name in all_data:
            final_ppl = all_data[model_name][-1]['val_ppl']
            final_ppls.append(final_ppl)
            labels.append(models[model_name])
            bar_colors.append(colors[model_name])
    
    bars = ax.bar(labels, final_ppls, color=bar_colors)
    ax.set_ylabel('Final Val PPL')
    ax.set_title('Final Performance')
    ax.grid(axis='y', alpha=0.3)
    
    for bar, ppl in zip(bars, final_ppls):
        ax.text(bar.get_x() + bar.get_width()/2., bar.get_height(),
               f'{ppl:.1f}', ha='center', va='bottom', fontweight='bold')
    
    plt.suptitle('Model Comparison', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved to {save_path}")
    else:
        plt.show()
    
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', type=str, default='merge',
                       choices=['merge', 'mod_compare', 'statistics', 'curves', 'all'])
    parser.add_argument('--checkpoint', type=str, default=None,
                       help='Dynamic model checkpoint')
    parser.add_argument('--checkpoint_mod', type=str, default=None,
                       help='Standard+MoD model checkpoint (for comparison)')
    parser.add_argument('--data_path', type=str, default='data/tiny')
    parser.add_argument('--results_dir', type=str, default='results')
    parser.add_argument('--output_dir', type=str, default='visualizations')
    parser.add_argument('--seq_length', type=int, default=128)
    parser.add_argument('--batch_size', type=int, default=8)
    args = parser.parse_args()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Training curves comparison
    if args.mode in ['curves', 'all']:
        print("\n" + "="*50)
        print("Comparing training curves...")
        print("="*50)
        compare_training_curves(args.results_dir, output_dir / 'training_curves.png')
    
    # Load dynamic model
    if args.mode in ['merge', 'mod_compare', 'statistics', 'all']:
        if not args.checkpoint:
            print("No checkpoint provided for visualization modes")
            return
        
        print(f"\nLoading dynamic model from {args.checkpoint}")
        model = DynamicMergeTransformer()
        checkpoint = torch.load(args.checkpoint, map_location=device)
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)
        model.to(device)
        
        visualizer = MergeVisualizer(model, device)
        
        # Load data
        data_dir = Path(args.data_path)
        val_dataset = ByteDataset(data_dir / 'validation.pt', args.seq_length)
        val_loader = DataLoader(val_dataset, batch_size=args.batch_size)
    
    # Merge pattern visualization
    if args.mode in ['merge', 'all']:
        print("\n" + "="*50)
        print("Visualizing merge patterns...")
        print("="*50)
        
        # 获取几个样本
        sample_batch = next(iter(val_loader))
        for i in range(min(3, sample_batch[0].shape[0])):
            input_ids = sample_batch[0][i:i+1]
            save_path = output_dir / f'merge_pattern_{i+1}.png'
            visualizer.visualize_merge_pattern(input_ids, save_path=save_path)
    
    # MoD comparison
    if args.mode in ['mod_compare', 'all'] and args.checkpoint_mod:
        print("\n" + "="*50)
        print("Comparing MoD computation patterns...")
        print("="*50)
        
        model_mod = StandardTransformerWithMoD()
        checkpoint_mod = torch.load(args.checkpoint_mod, map_location=device)
        if isinstance(checkpoint_mod, dict) and 'model_state_dict' in checkpoint_mod:
            model_mod.load_state_dict(checkpoint_mod['model_state_dict'])
        else:
            model_mod.load_state_dict(checkpoint_mod)
        
        sample_batch = next(iter(val_loader))
        input_ids = sample_batch[0][:1]
        
        save_path = output_dir / 'mod_comparison.png'
        visualizer.visualize_mod_comparison(input_ids, model_mod, save_path=save_path)
    
    # Statistics
    if args.mode in ['statistics', 'all']:
        print("\n" + "="*50)
        print("Analyzing merge statistics...")
        print("="*50)
        
        save_path = output_dir / 'merge_statistics.png'
        visualizer.analyze_merge_statistics(val_loader, n_samples=30, save_path=save_path)
    
    print(f"\nVisualization completed! Results saved to {output_dir}")


if __name__ == '__main__':
    main()


# """
# 可视化脚本
# 1. Merge pattern可视化 - 观察merge的内容是否合理
# 2. MoD计算图对比 - 观察merge是否使计算更dense
# 3. 训练曲线对比
# """

# import torch
# import torch.nn.functional as F
# import matplotlib.pyplot as plt
# import matplotlib.patches as mpatches
# import seaborn as sns
# import numpy as np
# from pathlib import Path
# import json
# import argparse
# import sys
# import os

# # 添加src目录到路径
# sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

# # 从train导入新的数据集类
# from train import OptimizedByteDataset
# from model import (
#     DynamicMergeTransformer, 
#     StandardTransformer,
#     StandardTransformerWithMoD,
#     PAD_TOKEN, BOS_TOKEN, EOS_TOKEN
# )


# def byte_to_char(byte_val):
#     """将byte值转换为可显示的字符"""
#     if byte_val == PAD_TOKEN:
#         return '▫'  # PAD
#     elif byte_val == BOS_TOKEN:
#         return '◀'  # BOS
#     elif byte_val == EOS_TOKEN:
#         return '▶'  # EOS
#     elif 32 <= byte_val <= 126:
#         return chr(byte_val)
#     else:
#         return '·'  # 不可打印字符


# def decode_bytes(byte_seq):
#     """将byte序列解码为字符串"""
#     # 去除PAD token
#     chars = [byte_to_char(b) for b in byte_seq if b != PAD_TOKEN]
#     return ''.join(chars)


# class MergeVisualizer:
#     """Merge模式可视化器"""
    
#     def __init__(self, model, device='cuda'):
#         self.model = model
#         self.device = device
#         self.model.eval()
    
#     @torch.no_grad()
#     def visualize_merge_pattern(self, input_ids, save_path=None, title=None):
#         """
#         可视化单个序列的merge模式
#         显示每层的merge决策
#         """
#         input_ids = input_ids.to(self.device)
        
#         # 调用模型
#         outputs = self.model(input_ids, input_ids)  # 使用输入作为标签
        
#         # 解析返回值
#         if isinstance(outputs, tuple) and len(outputs) >= 3:
#             _, _, merge_info = outputs
#         else:
#             print("No merge info available")
#             return None, None
        
#         # 获取token字符串
#         tokens = input_ids[0].cpu().tolist()
#         # 只显示非PAD部分
#         non_pad_len = sum(1 for t in tokens if t != PAD_TOKEN)
#         tokens = tokens[:min(non_pad_len, 50)]  # 最多显示50个
#         token_strs = [byte_to_char(t) for t in tokens]
        
#         merge_probs = merge_info.get('merge_probs', [])
#         seq_lens = merge_info.get('seq_lens', [])
        
#         if not merge_probs:
#             print("No merge probabilities in merge_info")
#             return None, None
        
#         n_layers = len(merge_probs)
#         if n_layers == 0:
#             return None, None
            
#         fig, axes = plt.subplots(n_layers, 1, figsize=(16, 2.5 * n_layers))
        
#         if n_layers == 1:
#             axes = [axes]
        
#         for layer_idx, (ax, probs) in enumerate(zip(axes, merge_probs)):
#             # 确保probs是numpy数组
#             if isinstance(probs, torch.Tensor):
#                 probs = probs[0].cpu().numpy()  # [L-1]
#             else:
#                 probs = np.array(probs[0]) if isinstance(probs, list) else np.array(probs)
            
#             # 只显示有效部分
#             display_len = min(len(probs), len(tokens) - 1)
#             probs = probs[:display_len]
            
#             if len(probs) == 0:
#                 continue
            
#             # 绘制热力图
#             probs_2d = probs.reshape(1, -1)
#             im = ax.imshow(probs_2d, cmap='RdYlGn', aspect='auto', vmin=0, vmax=1)
            
#             # X轴标签: token对
#             if layer_idx == 0:
#                 pair_labels = [f"{token_strs[i]}|{token_strs[i+1]}" 
#                               for i in range(display_len)]
#                 ax.set_xticks(range(len(pair_labels)))
#                 ax.set_xticklabels(pair_labels, rotation=45, ha='right', fontsize=8)
#             else:
#                 ax.set_xticks(range(len(probs)))
#                 ax.set_xticklabels([f"P{i}" for i in range(len(probs))], 
#                                    rotation=45, ha='right', fontsize=7)
            
#             ax.set_yticks([])
            
#             # 显示序列长度变化
#             if layer_idx < len(seq_lens) - 1 and seq_lens:
#                 len_info = f"L{layer_idx+1}: {seq_lens[layer_idx]}→{seq_lens[layer_idx+1]}"
#             else:
#                 len_info = f"L{layer_idx+1}"
#             ax.set_ylabel(len_info, fontsize=10, fontweight='bold')
            
#             plt.colorbar(im, ax=ax, fraction=0.02, pad=0.04)
            
#             # 标注概率值
#             for i, val in enumerate(probs):
#                 color = 'white' if val > 0.5 else 'black'
#                 ax.text(i, 0, f'{val:.1f}', ha='center', va='center', 
#                        color=color, fontsize=6, fontweight='bold')
        
#         # 标题
#         if title:
#             plt.suptitle(title, fontsize=12, fontweight='bold')
#         else:
#             text = decode_bytes(tokens[:30])
#             plt.suptitle(f'Merge Pattern: "{text}..."', fontsize=10)
        
#         plt.tight_layout()
        
#         if save_path:
#             plt.savefig(save_path, dpi=150, bbox_inches='tight')
#             print(f"Saved to {save_path}")
#         else:
#             plt.show()
        
#         plt.close()
#         return merge_probs, seq_lens
    
#     @torch.no_grad()
#     def analyze_merge_statistics(self, dataloader, n_samples=50, save_path=None):
#         """统计分析merge模式"""
#         all_probs = []
#         all_merge_counts = []
#         seq_lens_history = []
        
#         for batch_idx, (input_ids, labels) in enumerate(dataloader):
#             if batch_idx >= n_samples:
#                 break
            
#             # ========== 关键修改1: 将labels也移到相同设备 ==========
#             input_ids = input_ids.to(self.device)
#             labels = labels.to(self.device)  # 新增：确保标签和输入在同一设备
            
#             outputs = self.model(input_ids, labels)
            
#             if isinstance(outputs, tuple) and len(outputs) >= 3:
#                 _, _, merge_info = outputs
#             else:
#                 continue
            
#             merge_probs = merge_info.get('merge_probs', [])
#             seq_lens = merge_info.get('seq_lens', [])
            
#             for probs in merge_probs:
#                 if isinstance(probs, torch.Tensor):
#                     probs_np = probs.cpu().numpy().flatten()
#                 else:
#                     probs_np = np.array(probs).flatten()
#                 all_probs.extend(probs_np)
                
#                 # 计算merge比例
#                 if len(probs_np) > 0:
#                     merge_ratio = (probs_np > 0.5).mean()
#                     all_merge_counts.append(merge_ratio)
            
#             if seq_lens:
#                 seq_lens_history.append(seq_lens)
        
#         if not all_probs:
#             print("No merge data collected")
#             return
        
#         # 绘制统计图
#         fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        
#         # 1. Merge概率分布
#         ax = axes[0, 0]
#         ax.hist(all_probs, bins=30, alpha=0.7, color='steelblue', edgecolor='white')
#         ax.axvline(x=0.5, color='red', linestyle='--', label='Threshold')
#         ax.set_xlabel('Merge Probability')
#         ax.set_ylabel('Count')
#         ax.set_title('Distribution of Merge Probabilities')
#         ax.legend()
#         ax.grid(alpha=0.3)
        
#         # 2. Merge ratio随batch变化
#         ax = axes[0, 1]
#         ax.plot(all_merge_counts, alpha=0.7, color='steelblue')
#         ax.axhline(y=np.mean(all_merge_counts), color='red', linestyle='--',
#                   label=f'Mean: {np.mean(all_merge_counts):.2%}')
#         ax.set_xlabel('Layer (across batches)')
#         ax.set_ylabel('Merge Ratio')
#         ax.set_title('Merge Ratio Over Training Samples')
#         ax.legend()
#         ax.grid(alpha=0.3)
        
#         # 3. 序列长度压缩
#         ax = axes[1, 0]
#         if seq_lens_history and len(seq_lens_history[0]) > 0:
#             avg_lens = np.mean(seq_lens_history, axis=0)
#             layers = range(len(avg_lens))
#             ax.plot(layers, avg_lens, marker='o', linewidth=2, markersize=8)
#             ax.set_xlabel('Layer')
#             ax.set_ylabel('Sequence Length')
#             ax.set_title('Sequence Compression Through Layers')
#             ax.grid(alpha=0.3)
            
#             # 添加压缩比例标注
#             for i, (l, v) in enumerate(zip(layers, avg_lens)):
#                 if i > 0:
#                     ratio = v / avg_lens[i-1]
#                     ax.annotate(f'{ratio:.0%}', (l, v), textcoords="offset points",
#                                xytext=(0, 10), ha='center', fontsize=8)
        
#         # 4. 统计摘要
#         ax = axes[1, 1]
#         ax.axis('off')
        
#         stats_text = f"""
#         Merge Statistics Summary
#         ========================
        
#         Total samples analyzed: {n_samples}
        
#         Merge Probability:
#           Mean: {np.mean(all_probs):.3f}
#           Std:  {np.std(all_probs):.3f}
          
#         Merge Ratio (prob > 0.5):
#           Mean: {np.mean(all_merge_counts):.1%}
#           Min:  {np.min(all_merge_counts):.1%}
#           Max:  {np.max(all_merge_counts):.1%}
#         """
        
#         if seq_lens_history and len(seq_lens_history[0]) > 0:
#             stats_text += f"""
#         Compression:
#           Initial: {seq_lens_history[0][0]}
#           Final:   {seq_lens_history[0][-1]}
#           Ratio:   {seq_lens_history[0][-1]/seq_lens_history[0][0]:.1%}
#         """
        
#         ax.text(0.1, 0.9, stats_text, transform=ax.transAxes, 
#                fontsize=10, verticalalignment='top', fontfamily='monospace')
        
#         plt.suptitle('Merge Pattern Analysis', fontsize=14, fontweight='bold')
#         plt.tight_layout()
        
#         if save_path:
#             plt.savefig(save_path, dpi=150, bbox_inches='tight')
#             print(f"Saved to {save_path}")
#         else:
#             plt.show()
        
#         plt.close()


# def compare_training_curves(results_dir, save_path=None):
#     """对比不同模型的训练曲线"""
#     results_dir = Path(results_dir)
    
#     models = {
#         'dynamic': 'Dynamic Merge + MoD',
#         'standard': 'Standard',
#         'standard_mod': 'Standard + MoD'
#     }
#     colors = {'dynamic': 'steelblue', 'standard': 'forestgreen', 'standard_mod': 'coral'}
    
#     all_data = {}
    
#     for model_name in models:
#         log_path = results_dir / model_name / 'log.json'
#         if log_path.exists():
#             with open(log_path, 'r') as f:
#                 all_data[model_name] = json.load(f)
    
#     if not all_data:
#         print("No training logs found!")
#         return
    
#     fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
#     # 1. Training Loss
#     ax = axes[0]
#     for model_name, data in all_data.items():
#         epochs = [d['epoch'] for d in data]
#         train_losses = [d.get('train_loss', d.get('loss', 0)) for d in data]
#         ax.plot(epochs, train_losses, marker='o', label=models[model_name],
#                color=colors[model_name], linewidth=2, markersize=5)
#     ax.set_xlabel('Epoch')
#     ax.set_ylabel('Train Loss')
#     ax.set_title('Training Loss')
#     ax.legend()
#     ax.grid(alpha=0.3)
    
#     # 2. Validation PPL
#     ax = axes[1]
#     for model_name, data in all_data.items():
#         epochs = [d['epoch'] for d in data]
#         val_ppls = [d.get('val_ppl', d.get('ppl', 0)) for d in data]
#         ax.plot(epochs, val_ppls, marker='o', label=models[model_name],
#                color=colors[model_name], linewidth=2, markersize=5)
#     ax.set_xlabel('Epoch')
#     ax.set_ylabel('Validation PPL')
#     ax.set_title('Validation Perplexity')
#     ax.legend()
#     ax.grid(alpha=0.3)
    
#     # 3. Final Results Bar Chart
#     ax = axes[2]
#     final_ppls = []
#     labels = []
#     bar_colors = []
    
#     for model_name in models:
#         if model_name in all_data:
#             final_ppl = all_data[model_name][-1].get('val_ppl', all_data[model_name][-1].get('ppl', 0))
#             final_ppls.append(final_ppl)
#             labels.append(models[model_name])
#             bar_colors.append(colors[model_name])
    
#     bars = ax.bar(labels, final_ppls, color=bar_colors)
#     ax.set_ylabel('Final Val PPL')
#     ax.set_title('Final Performance')
#     ax.grid(axis='y', alpha=0.3)
    
#     for bar, ppl in zip(bars, final_ppls):
#         ax.text(bar.get_x() + bar.get_width()/2., bar.get_height(),
#                f'{ppl:.1f}', ha='center', va='bottom', fontweight='bold')
    
#     plt.suptitle('Model Comparison', fontsize=14, fontweight='bold')
#     plt.tight_layout()
    
#     if save_path:
#         plt.savefig(save_path, dpi=150, bbox_inches='tight')
#         print(f"Saved to {save_path}")
#     else:
#         plt.show()
    
#     plt.close()


# def main():
#     parser = argparse.ArgumentParser()
#     parser.add_argument('--mode', type=str, default='merge',
#                        choices=['merge', 'statistics', 'curves', 'all'])
#     parser.add_argument('--checkpoint', type=str, default=None,
#                        help='Dynamic model checkpoint')
#     parser.add_argument('--data_path', type=str, default='./data/processed_50M')
#     parser.add_argument('--results_dir', type=str, default='./results_50M')
#     parser.add_argument('--output_dir', type=str, default='./visualizations_50M')
#     parser.add_argument('--seq_length', type=int, default=256)
#     parser.add_argument('--batch_size', type=int, default=8)
    
#     # 模型配置
#     parser.add_argument('--d_model', type=int, default=512)
#     parser.add_argument('--n_layers', type=int, default=6)
#     parser.add_argument('--n_heads', type=int, default=8)
#     parser.add_argument('--temperature', type=float, default=1.0)
#     parser.add_argument('--capacity_factor', type=float, default=0.5)
    
#     args = parser.parse_args()
    
#     # ========== 关键修改2: 更健壮的设备检测 ==========
#     device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
#     if device.type == 'cuda':
#         print(f"Using GPU: {torch.cuda.get_device_name(0)}")
#     else:
#         print("Using CPU (CUDA not available)")
    
#     output_dir = Path(args.output_dir)
#     output_dir.mkdir(parents=True, exist_ok=True)
    
#     # Training curves comparison
#     if args.mode in ['curves', 'all']:
#         print("\n" + "="*50)
#         print("Comparing training curves...")
#         print("="*50)
#         compare_training_curves(args.results_dir, output_dir / 'training_curves.png')
    
#     # Load dynamic model
#     if args.mode in ['merge', 'statistics', 'all']:
#         if not args.checkpoint:
#             print("No checkpoint provided for visualization modes")
#             return
        
#         print(f"\nLoading dynamic model from {args.checkpoint}")
        
#         # 创建模型
#         from model import DynamicMergeTransformer
        
#         model = DynamicMergeTransformer(
#             d_model=args.d_model,
#             n_layers=args.n_layers,
#             n_heads=args.n_heads,
#             temperature=args.temperature,
#             capacity_factor=args.capacity_factor
#         )
        
#         # 加载检查点
#         checkpoint = torch.load(args.checkpoint, map_location=device)
        
#         # 处理可能的数据并行包装
#         if isinstance(checkpoint, dict):
#             if 'model_state_dict' in checkpoint:
#                 state_dict = checkpoint['model_state_dict']
#             elif 'state_dict' in checkpoint:
#                 state_dict = checkpoint['state_dict']
#             else:
#                 state_dict = checkpoint
#         else:
#             state_dict = checkpoint
        
#         # 移除"module."前缀
#         if any(key.startswith('module.') for key in state_dict.keys()):
#             state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
        
#         model.load_state_dict(state_dict, strict=False)
#         model.to(device)
#         model.eval()  # 确保模型处于评估模式
        
#         visualizer = MergeVisualizer(model, device)
        
#         # Load data
#         data_dir = Path(args.data_path)
        
#         # 查找验证集文件
#         val_file = None
#         for val_name in ['validation.npy', 'val.npy', 'validation.pt', 'val.pt']:
#             if (data_dir / val_name).exists():
#                 val_file = data_dir / val_name
#                 break
        
#         if not val_file:
#             print(f"Error: No validation data found in {data_dir}")
#             return
        
#         val_dataset = OptimizedByteDataset(str(val_file), args.seq_length)
#         val_loader = torch.utils.data.DataLoader(
#             val_dataset, 
#             batch_size=args.batch_size,
#             num_workers=4 if device.type == 'cuda' else 0,  # CPU时禁用多线程
#             pin_memory=True if device.type == 'cuda' else False
#         )
    
#     # Merge pattern visualization
#     if args.mode in ['merge', 'all']:
#         print("\n" + "="*50)
#         print("Visualizing merge patterns...")
#         print("="*50)
        
#         # 获取几个样本
#         try:
#             sample_batch = next(iter(val_loader))
#             for i in range(min(3, sample_batch[0].shape[0])):
#                 input_ids = sample_batch[0][i:i+1]
#                 save_path = output_dir / f'merge_pattern_{i+1}.png'
#                 visualizer.visualize_merge_pattern(input_ids, save_path=save_path)
#         except Exception as e:
#             print(f"Error visualizing merge patterns: {e}")
    
#     # Statistics
#     if args.mode in ['statistics', 'all']:
#         print("\n" + "="*50)
#         print("Analyzing merge statistics...")
#         print("="*50)
        
#         save_path = output_dir / 'merge_statistics.png'
#         try:
#             visualizer.analyze_merge_statistics(val_loader, n_samples=30, save_path=save_path)
#         except Exception as e:
#             print(f"Error analyzing merge statistics: {e}")
#             import traceback
#             traceback.print_exc()
    
#     print(f"\nVisualization completed! Results saved to {output_dir}")


# if __name__ == '__main__':
#     main()
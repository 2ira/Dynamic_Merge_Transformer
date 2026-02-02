"""
Visualization Script
可视化merge patterns、对比不同模型、分析学到的策略
"""

import torch
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from pathlib import Path
import json

from model import DynamicMergeTransformer
from baselines import StandardTransformer, FixedMergeTransformer


class MergeVisualizer:
    """可视化merge patterns"""
    
    def __init__(self, model, tokenizer, device='cuda'):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.model.eval()
    
    @torch.no_grad()
    def visualize_merge_pattern(self, text, save_path=None):
        """
        可视化一个句子的merge pattern
        
        Args:
            text: 输入文本
            save_path: 保存路径
        """
        # Tokenize
        tokens = self.tokenizer.encode(text)
        token_strs = [self.tokenizer.decode([t]) for t in tokens]
        
        input_ids = torch.tensor([tokens], device=self.device)
        
        # Forward with merge info
        _, logits, merge_info = self.model(
            input_ids,
            return_merge_info=True
        )
        
        # 提取merge decisions
        merge_decisions = merge_info['merge_decisions']
        seq_lengths = merge_info['sequence_lengths']
        
        # 创建图
        n_layers = len(merge_decisions)
        fig, axes = plt.subplots(n_layers, 1, figsize=(16, 2 * n_layers))
        
        if n_layers == 1:
            axes = [axes]
        
        for layer_idx, (ax, decisions) in enumerate(zip(axes, merge_decisions)):
            decisions = decisions[0].numpy()  # [seq_len-1]
            
            # 绘制heatmap
            decisions_2d = decisions.reshape(1, -1)
            
            im = ax.imshow(decisions_2d, cmap='RdYlGn', aspect='auto', vmin=0, vmax=1)
            
            # 设置x轴标签（token pairs）
            if layer_idx == 0:
                # 第一层显示原始tokens
                pair_labels = [f"{token_strs[i]}|{token_strs[i+1]}" 
                              for i in range(len(decisions))]
                ax.set_xticks(range(len(pair_labels)))
                ax.set_xticklabels(pair_labels, rotation=45, ha='right')
            else:
                ax.set_xticks(range(len(decisions)))
                ax.set_xticklabels([f"Pair {i}" for i in range(len(decisions))], 
                                   rotation=45, ha='right')
            
            ax.set_yticks([])
            ax.set_ylabel(f'Layer {layer_idx + 1}', fontsize=12, fontweight='bold')
            
            # 添加colorbar
            plt.colorbar(im, ax=ax, fraction=0.02, pad=0.04)
            
            # 在每个格子上标注概率值
            for i, val in enumerate(decisions):
                if val > 0.5:  # 高概率merge
                    color = 'white'
                    label = f'{val:.2f}'
                else:
                    color = 'black'
                    label = f'{val:.2f}'
                ax.text(i, 0, label, ha='center', va='center', 
                       color=color, fontsize=8, fontweight='bold')
        
        plt.suptitle(f'Merge Patterns: "{text}"', fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved to {save_path}")
        else:
            plt.show()
        
        plt.close()
        
        return merge_decisions, seq_lengths
    
    @torch.no_grad()
    def compare_merge_strategies(self, texts, save_path=None):
        """
        对比多个句子的merge策略
        看模型是否学到不同的patterns
        """
        fig, axes = plt.subplots(len(texts), 1, figsize=(14, 3 * len(texts)))
        
        if len(texts) == 1:
            axes = [axes]
        
        for text_idx, (ax, text) in enumerate(zip(axes, texts)):
            # Tokenize
            tokens = self.tokenizer.encode(text)
            token_strs = [self.tokenizer.decode([t]) for t in tokens]
            
            input_ids = torch.tensor([tokens], device=self.device)
            
            # Get merge info
            _, _, merge_info = self.model(input_ids, return_merge_info=True)
            
            # 只看第一层的merge decisions
            decisions = merge_info['merge_decisions'][0][0].numpy()
            
            # 绘制
            decisions_2d = decisions.reshape(1, -1)
            im = ax.imshow(decisions_2d, cmap='RdYlGn', aspect='auto', vmin=0, vmax=1)
            
            # Token pairs作为x轴
            pair_labels = [f"{token_strs[i]}|{token_strs[i+1]}" 
                          for i in range(len(decisions))]
            ax.set_xticks(range(len(pair_labels)))
            ax.set_xticklabels(pair_labels, rotation=45, ha='right')
            ax.set_yticks([])
            ax.set_ylabel(f'Text {text_idx + 1}', fontsize=10, fontweight='bold')
            
            # 标题
            ax.set_title(f'"{text[:50]}..."', fontsize=9, style='italic')
            
            # Colorbar
            plt.colorbar(im, ax=ax, fraction=0.02, pad=0.04)
        
        plt.suptitle('Comparison: Merge Strategies for Different Texts', 
                    fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved to {save_path}")
        else:
            plt.show()
        
        plt.close()
    
    @torch.no_grad()
    def analyze_merge_statistics(self, dataloader, n_samples=100, save_path=None):
        """
        统计分析merge patterns
        - 每层平均merge多少tokens
        - 哪些位置更容易被merge
        - merge概率的分布
        """
        all_merge_probs = [[] for _ in range(len(self.model.blocks) - 1)]
        all_merge_counts = [[] for _ in range(len(self.model.blocks) - 1)]
        
        for batch_idx, (input_ids, _) in enumerate(dataloader):
            if batch_idx >= n_samples:
                break
            
            input_ids = input_ids.to(self.device)
            
            _, _, merge_info = self.model(input_ids, return_merge_info=True)
            
            for layer_idx, decisions in enumerate(merge_info['merge_decisions']):
                # decisions: [batch, seq_len-1]
                probs = decisions.cpu().numpy()
                
                all_merge_probs[layer_idx].extend(probs.flatten())
                all_merge_counts[layer_idx].append((probs > 0.5).sum())
        
        # 绘制统计图
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # 1. 每层merge probability分布
        ax = axes[0, 0]
        for layer_idx, probs in enumerate(all_merge_probs):
            ax.hist(probs, bins=50, alpha=0.5, label=f'Layer {layer_idx + 1}')
        ax.set_xlabel('Merge Probability')
        ax.set_ylabel('Count')
        ax.set_title('Distribution of Merge Probabilities')
        ax.legend()
        ax.grid(alpha=0.3)
        
        # 2. 每层平均merge数量
        ax = axes[0, 1]
        avg_merges = [np.mean(counts) for counts in all_merge_counts]
        std_merges = [np.std(counts) for counts in all_merge_counts]
        layers = list(range(1, len(avg_merges) + 1))
        
        ax.bar(layers, avg_merges, yerr=std_merges, capsize=5)
        ax.set_xlabel('Layer')
        ax.set_ylabel('Average Number of Merges')
        ax.set_title('Merges per Layer')
        ax.set_xticks(layers)
        ax.grid(axis='y', alpha=0.3)
        
        # 3. Merge probability vs layer (boxplot)
        ax = axes[1, 0]
        data_for_boxplot = []
        labels = []
        for layer_idx, probs in enumerate(all_merge_probs):
            data_for_boxplot.append(probs)
            labels.append(f'L{layer_idx + 1}')
        
        ax.boxplot(data_for_boxplot, labels=labels)
        ax.set_xlabel('Layer')
        ax.set_ylabel('Merge Probability')
        ax.set_title('Merge Probability Distribution per Layer')
        ax.grid(axis='y', alpha=0.3)
        
        # 4. Compression ratio per layer
        ax = axes[1, 1]
        seq_lengths = merge_info['sequence_lengths']
        compression_ratios = [seq_lengths[i+1] / seq_lengths[i] 
                             for i in range(len(seq_lengths) - 1)]
        
        layers = list(range(1, len(compression_ratios) + 1))
        ax.plot(layers, compression_ratios, marker='o', linewidth=2, markersize=8)
        ax.axhline(y=1.0, color='r', linestyle='--', alpha=0.5, label='No compression')
        ax.set_xlabel('Layer')
        ax.set_ylabel('Compression Ratio')
        ax.set_title('Sequence Length Compression per Layer')
        ax.set_xticks(layers)
        ax.legend()
        ax.grid(alpha=0.3)
        
        plt.suptitle('Statistical Analysis of Merge Patterns', 
                    fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved to {save_path}")
        else:
            plt.show()
        
        plt.close()
        
        return {
            'merge_probs': all_merge_probs,
            'merge_counts': all_merge_counts,
            'avg_merges': avg_merges,
        }


def compare_models_performance(results_dir, save_path=None):
    """
    对比不同模型的性能
    从training logs中读取数据
    """
    models = ['dynamic_merge', 'standard', 'fixed_merge']
    colors = ['blue', 'green', 'red']
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    all_data = {}
    
    for model_name in models:
        log_path = Path(results_dir) / model_name / 'training_log.json'
        if log_path.exists():
            with open(log_path, 'r') as f:
                all_data[model_name] = json.load(f)
    
    if not all_data:
        print("No training logs found!")
        return
    
    # 1. Training loss
    ax = axes[0]
    for model_name, color in zip(models, colors):
        if model_name in all_data:
            data = all_data[model_name]
            epochs = [d['epoch'] for d in data]
            train_losses = [d['train_loss'] for d in data]
            ax.plot(epochs, train_losses, marker='o', label=model_name, color=color)
    
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Train Loss')
    ax.set_title('Training Loss Comparison')
    ax.legend()
    ax.grid(alpha=0.3)
    
    # 2. Validation perplexity
    ax = axes[1]
    for model_name, color in zip(models, colors):
        if model_name in all_data:
            data = all_data[model_name]
            epochs = [d['epoch'] for d in data]
            val_ppls = [d['val_perplexity'] for d in data]
            ax.plot(epochs, val_ppls, marker='o', label=model_name, color=color)
    
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Validation Perplexity')
    ax.set_title('Validation Perplexity Comparison')
    ax.legend()
    ax.grid(alpha=0.3)
    
    # 3. Final metrics bar chart
    ax = axes[2]
    final_ppls = []
    labels = []
    
    for model_name in models:
        if model_name in all_data:
            final_ppl = all_data[model_name][-1]['val_perplexity']
            final_ppls.append(final_ppl)
            labels.append(model_name.replace('_', ' ').title())
    
    bars = ax.bar(labels, final_ppls, color=colors[:len(labels)])
    ax.set_ylabel('Final Validation Perplexity')
    ax.set_title('Final Performance Comparison')
    ax.grid(axis='y', alpha=0.3)
    
    # 标注数值
    for bar, ppl in zip(bars, final_ppls):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
               f'{ppl:.2f}',
               ha='center', va='bottom', fontweight='bold')
    
    plt.suptitle('Model Performance Comparison', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved to {save_path}")
    else:
        plt.show()
    
    plt.close()


def main():
    """运行可视化"""
    import argparse
    from transformers import GPT2Tokenizer
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to model checkpoint')
    parser.add_argument('--output_dir', type=str, default='./visualizations',
                       help='Output directory')
    parser.add_argument('--device', type=str, default='cuda',
                       help='Device')
    args = parser.parse_args()
    
    # 创建输出目录
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 加载模型
    print("Loading model...")
    checkpoint = torch.load(args.checkpoint, map_location=args.device)
    model_args = argparse.Namespace(**checkpoint['args'])
    
    tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
    
    model = DynamicMergeTransformer(
        vocab_size=tokenizer.vocab_size,
        d_model=model_args.d_model,
        n_layers=model_args.n_layers,
        n_heads=model_args.n_heads,
        use_proxy=True,
    )
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(args.device)
    
    # 创建visualizer
    visualizer = MergeVisualizer(model, tokenizer, args.device)
    
    # 1. 可视化单个句子
    print("\n1. Visualizing merge patterns for sample sentences...")
    
    sample_texts = [
        "The quick brown fox jumps over the lazy dog.",
        "In the beginning was the Word, and the Word was with God.",
        "To be or not to be, that is the question.",
    ]
    
    for i, text in enumerate(sample_texts):
        print(f"   Text {i+1}: {text}")
        save_path = output_dir / f'merge_pattern_{i+1}.png'
        visualizer.visualize_merge_pattern(text, save_path=save_path)
    
    # 2. 对比不同句子
    print("\n2. Comparing merge strategies...")
    save_path = output_dir / 'merge_comparison.png'
    visualizer.compare_merge_strategies(sample_texts, save_path=save_path)
    
    print("\n✅ Visualization completed!")
    print(f"Results saved to {output_dir}")


if __name__ == '__main__':
    main()

"""
训练脚本 - 支持所有模型类型
"""
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
import numpy as np
from tqdm import tqdm
import json
from pathlib import Path
import argparse

from src.model import DynamicMergeTransformer, count_parameters
from src.baselines import StandardTransformer, FixedMergeTransformer


class TextDataset(Dataset):
    """文本数据集"""
    def __init__(self, data_path, tokenizer, seq_length=128):
        self.seq_length = seq_length
        
        print(f"Loading data from {data_path}...")
        with open(data_path, 'r', encoding='utf-8') as f:
            text = f.read()
        
        print("Tokenizing...")
        self.tokens = tokenizer.encode(text)
        self.n_sequences = len(self.tokens) // seq_length
        print(f"Total tokens: {len(self.tokens)}, Sequences: {self.n_sequences}")
    
    def __len__(self):
        return self.n_sequences
    
    def __getitem__(self, idx):
        start = idx * self.seq_length
        end = start + self.seq_length
        input_ids = torch.tensor(self.tokens[start:end], dtype=torch.long)
        labels = torch.tensor(self.tokens[start+1:end+1], dtype=torch.long)
        return input_ids, labels


def create_model(args):
    """创建模型"""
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
    return model


def train_epoch(model, dataloader, optimizer, scheduler, device):
    """训练一个epoch"""
    model.train()
    total_loss = 0
    
    for input_ids, labels in tqdm(dataloader, desc='Training'):
        input_ids = input_ids.to(device)
        labels = labels.to(device)
        
        loss, _ = model(input_ids, labels)
        
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if scheduler:
            scheduler.step()
        
        total_loss += loss.item()
    
    return total_loss / len(dataloader)


@torch.no_grad()
def evaluate(model, dataloader, device):
    """评估"""
    model.eval()
    total_loss = 0
    
    for input_ids, labels in tqdm(dataloader, desc='Evaluating'):
        input_ids = input_ids.to(device)
        labels = labels.to(device)
        loss, _ = model(input_ids, labels)
        total_loss += loss.item()
    
    avg_loss = total_loss / len(dataloader)
    return avg_loss, np.exp(avg_loss)


def main(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    # Tokenizer
    from transformers import GPT2Tokenizer
    tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
    args.vocab_size = tokenizer.vocab_size
    
    # 数据
    data_dir = Path(args.data_path)
    train_data = TextDataset(data_dir / 'train.txt', tokenizer, args.seq_length)
    val_data = TextDataset(data_dir / 'val.txt', tokenizer, args.seq_length)
    
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=args.batch_size, shuffle=False)
    
    # 模型
    print(f"\nCreating {args.model_type} model...")
    model = create_model(args).to(device)
    params = count_parameters(model)
    print(f"Parameters: {params['total_M']:.2f}M")
    
    # 优化器
    optimizer = AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.01)
    scheduler = CosineAnnealingLR(optimizer, T_max=len(train_loader)*args.epochs)
    
    # 训练
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    
    best_val_loss = float('inf')
    log = []
    
    for epoch in range(args.epochs):
        print(f"\nEpoch {epoch+1}/{args.epochs}")
        
        train_loss = train_epoch(model, train_loader, optimizer, scheduler, device)
        val_loss, val_ppl = evaluate(model, val_loader, device)
        
        print(f"Train Loss: {train_loss:.4f}")
        print(f"Val Loss: {val_loss:.4f}, Perplexity: {val_ppl:.2f}")
        
        log.append({'epoch': epoch+1, 'train_loss': train_loss, 
                   'val_loss': val_loss, 'val_perplexity': val_ppl})
        
        # 保存
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            checkpoint = {
                'model_state_dict': model.state_dict(),
                'args': vars(args),
                'epoch': epoch,
            }
            torch.save(checkpoint, save_dir / 'best.pt')
            print(f"✅ New best model saved!")
    
    # 保存日志
    with open(save_dir / 'log.json', 'w') as f:
        json.dump(log, f, indent=2)
    
    print(f"\n✅ Training completed! Best Val Perplexity: {np.exp(best_val_loss):.2f}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_type', type=str, default='dynamic_merge',
                       choices=['dynamic_merge', 'standard', 'fixed_merge'])
    parser.add_argument('--data_path', type=str, default='data/tiny')
    parser.add_argument('--save_dir', type=str, default='results/dynamic_merge')
    parser.add_argument('--d_model', type=int, default=256)
    parser.add_argument('--n_layers', type=int, default=4)
    parser.add_argument('--n_heads', type=int, default=4)
    parser.add_argument('--seq_length', type=int, default=128)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--learning_rate', type=float, default=3e-4)
    parser.add_argument('--merge_threshold', type=float, default=0.5)
    parser.add_argument('--merge_ratio', type=float, default=0.5)
    
    args = parser.parse_args()
    main(args)

"""
训练脚本 - 修复版
"""
import torch
from torch.utils.data import DataLoader, Dataset
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
import argparse
from pathlib import Path
from tqdm import tqdm
import json
import math
import numpy as np

from model import (
    DynamicMergeTransformer, 
    StandardTransformer, 
    StandardTransformerWithMoD,
    PAD_TOKEN
)


class ByteDataset(Dataset):
    """Byte-level数据集"""
    def __init__(self, data_path, seq_length=128):
        self.seq_length = seq_length
        self.data = torch.load(data_path)
        self.pad_token = PAD_TOKEN

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        seq = self.data[idx]
        
        # Truncate or pad
        if len(seq) > self.seq_length:
            seq = seq[:self.seq_length]
        else:
            seq = seq + [self.pad_token] * (self.seq_length - len(seq))
        
        # 注意: 这里返回完整序列，loss计算时再shift
        input_ids = torch.tensor(seq, dtype=torch.long)
        labels = torch.tensor(seq, dtype=torch.long)
        
        return input_ids, labels


def train(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Data
    data_dir = Path(args.data_path)
    train_data = ByteDataset(data_dir / 'train.pt', args.seq_length)
    val_data = ByteDataset(data_dir / 'validation.pt', args.seq_length)

    train_loader = DataLoader(
        train_data, 
        batch_size=args.batch_size, 
        shuffle=True,
        num_workers=0,
        pin_memory=True if device.type == 'cuda' else False
    )
    val_loader = DataLoader(
        val_data, 
        batch_size=args.batch_size,
        num_workers=0
    )

    print(f"Train samples: {len(train_data)}, Val samples: {len(val_data)}")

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

    model.to(device)
    print(f"Model: {args.model_type}, Params: {model.count_params():,}")

    # Optimizer
    optimizer = AdamW(
        model.parameters(), 
        lr=args.lr,
        weight_decay=0.01,
        betas=(0.9, 0.95)
    )
    
    # Scheduler
    total_steps = len(train_loader) * args.epochs
    scheduler = CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=1e-6)

    # Save directory
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    
    best_val_loss = float('inf')
    log = []

    # Training loop
    for epoch in range(args.epochs):
        model.train()
        total_loss = 0
        total_aux_loss = 0
        merge_counts = []

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs}")
        
        for batch_idx, (input_ids, labels) in enumerate(pbar):
            input_ids = input_ids.to(device)
            labels = labels.to(device)
            
            # Forward (注意：模型内部会做shift)
            optimizer.zero_grad()  # ✓ 先清零
            
            if args.model_type == 'dynamic':
                loss, logits, merge_info = model(
                    input_ids, labels, 
                    return_merge_info=True,
                    epoch=epoch, 
                    total_epochs=args.epochs
                )
                # 记录merge信息
                if merge_info['merge_probs']:
                    avg_merge = sum(
                        (p > 0.5).float().mean().item() 
                        for p in merge_info['merge_probs']
                    ) / len(merge_info['merge_probs'])
                    merge_counts.append(avg_merge)
            else:
                loss, logits = model(input_ids, labels)
            
            # Backward
            loss.backward()
            
            # Gradient clipping
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            
            # Update
            optimizer.step()
            scheduler.step()
            
            total_loss += loss.item()
            
            # Update progress bar
            pbar.set_postfix({
                'loss': f"{loss.item():.4f}",
                'lr': f"{optimizer.param_groups[0]['lr']:.2e}",
                'grad': f"{grad_norm:.2f}"
            })

        avg_train_loss = total_loss / len(train_loader)
        train_ppl = math.exp(min(avg_train_loss, 20))

        # Validation
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for input_ids, labels in val_loader:
                input_ids = input_ids.to(device)
                labels = labels.to(device)
                loss, _ = model(input_ids, labels)
                val_loss += loss.item()

        avg_val_loss = val_loss / len(val_loader)
        val_ppl = math.exp(min(avg_val_loss, 20))

        # Log
        epoch_log = {
            'epoch': epoch + 1,
            'train_loss': avg_train_loss,
            'train_ppl': train_ppl,
            'val_loss': avg_val_loss,
            'val_ppl': val_ppl,
            'lr': optimizer.param_groups[0]['lr']
        }
        
        if merge_counts:
            epoch_log['avg_merge_ratio'] = sum(merge_counts) / len(merge_counts)
        
        log.append(epoch_log)

        # Print
        print(f"\nEpoch {epoch+1}/{args.epochs}")
        print(f"  Train Loss: {avg_train_loss:.4f} | PPL: {train_ppl:.2f}")
        print(f"  Val Loss:   {avg_val_loss:.4f} | PPL: {val_ppl:.2f}")
        if merge_counts:
            print(f"  Avg Merge Ratio: {epoch_log['avg_merge_ratio']:.2%}")

        # Save best
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), save_dir / 'best.pt')
            print(f"  ✓ New best model saved!")

        # Save checkpoint
        torch.save({
            'epoch': epoch + 1,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'val_loss': avg_val_loss,
        }, save_dir / 'last.pt')

    # Save log
    with open(save_dir / 'log.json', 'w') as f:
        json.dump(log, f, indent=2)
    
    print(f"\nTraining completed!")
    print(f"Best Val Loss: {best_val_loss:.4f} | PPL: {math.exp(best_val_loss):.2f}")
    print(f"Results saved to {save_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    
    # Model
    parser.add_argument('--model_type', type=str, default='dynamic',
                       choices=['dynamic', 'standard', 'standard_mod'])
    parser.add_argument('--d_model', type=int, default=256)
    parser.add_argument('--n_layers', type=int, default=4)
    parser.add_argument('--n_heads', type=int, default=4)
    parser.add_argument('--dropout', type=float, default=0.1)
    parser.add_argument('--temperature', type=float, default=1.0)
    parser.add_argument('--capacity_factor', type=float, default=0.5)
    
    # Data
    parser.add_argument('--data_path', type=str, default='data/tiny')
    parser.add_argument('--seq_length', type=int, default=128)
    
    # Training
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--lr', type=float, default=3e-4)
    
    # Output
    parser.add_argument('--save_dir', type=str, default='results/dynamic')
    
    args = parser.parse_args()
    train(args)

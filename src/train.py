# """
# 训练脚本 - 修复版
# """
# import torch
# from torch.utils.data import DataLoader, Dataset
# from torch.optim import AdamW
# from torch.optim.lr_scheduler import CosineAnnealingLR
# import argparse
# from pathlib import Path
# from tqdm import tqdm
# import json
# import math
# import numpy as np

# from model import (
#     DynamicMergeTransformer, 
#     StandardTransformer, 
#     StandardTransformerWithMoD,
#     PAD_TOKEN
# )


# class ByteDataset(Dataset):
#     """Byte-level数据集"""
#     def __init__(self, data_path, seq_length=128):
#         self.seq_length = seq_length
#         self.data = torch.load(data_path)
#         self.pad_token = PAD_TOKEN

#     def __len__(self):
#         return len(self.data)

#     def __getitem__(self, idx):
#         seq = self.data[idx]
        
#         # Truncate or pad
#         if len(seq) > self.seq_length:
#             seq = seq[:self.seq_length]
#         else:
#             seq = seq + [self.pad_token] * (self.seq_length - len(seq))
        
#         # 注意: 这里返回完整序列，loss计算时再shift
#         input_ids = torch.tensor(seq, dtype=torch.long)
#         labels = torch.tensor(seq, dtype=torch.long)
        
#         return input_ids, labels


# def train(args):
#     device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
#     print(f"Using device: {device}")

#     # Data
#     data_dir = Path(args.data_path)
#     train_data = ByteDataset(data_dir / 'train.pt', args.seq_length)
#     val_data = ByteDataset(data_dir / 'validation.pt', args.seq_length)

#     train_loader = DataLoader(
#         train_data, 
#         batch_size=args.batch_size, 
#         shuffle=True,
#         num_workers=16, # multi-thread loading  
#         pin_memory=True if device.type == 'cuda' else False
#     )
#     val_loader = DataLoader(
#         val_data, 
#         batch_size=args.batch_size,
#         num_workers=0
#     )

#     print(f"Train samples: {len(train_data)}, Val samples: {len(val_data)}")

#     # Model
#     model_kwargs = {
#         'd_model': args.d_model,
#         'n_layers': args.n_layers,
#         'n_heads': args.n_heads,
#         'dropout': args.dropout,
#     }
    
#     if args.model_type == 'dynamic':
#         model = DynamicMergeTransformer(
#             **model_kwargs,
#             temperature=args.temperature,
#             capacity_factor=args.capacity_factor
#         )
#     elif args.model_type == 'standard_mod':
#         model = StandardTransformerWithMoD(
#             **model_kwargs,
#             capacity_factor=args.capacity_factor
#         )
#     else:
#         model = StandardTransformer(**model_kwargs)

#     model.to(device)
#     print(f"Model: {args.model_type}, Params: {model.count_params():,}")

#     # Optimizer
#     optimizer = AdamW(
#         model.parameters(), 
#         lr=args.lr,
#         weight_decay=0.01,
#         betas=(0.9, 0.95)
#     )
    
#     # Scheduler
#     total_steps = len(train_loader) * args.epochs
#     scheduler = CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=1e-6)

#     # Save directory
#     save_dir = Path(args.save_dir)
#     save_dir.mkdir(parents=True, exist_ok=True)
    
#     best_val_loss = float('inf')
#     log = []

#     # Training loop
#     for epoch in range(args.epochs):
#         model.train()
#         total_loss = 0
#         total_aux_loss = 0
#         merge_counts = []

#         pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs}")
        
#         for batch_idx, (input_ids, labels) in enumerate(pbar):
#             input_ids = input_ids.to(device)
#             labels = labels.to(device)
            
#             # Forward (注意：模型内部会做shift)
#             optimizer.zero_grad()  # ✓ 先清零
            
#             if args.model_type == 'dynamic':
#                 loss, logits, merge_info = model(
#                     input_ids, labels, 
#                     return_merge_info=True,
#                     epoch=epoch, 
#                     total_epochs=args.epochs
#                 )
#                 # 记录merge信息
#                 if merge_info['merge_probs']:
#                     avg_merge = sum(
#                         (p > 0.5).float().mean().item() 
#                         for p in merge_info['merge_probs']
#                     ) / len(merge_info['merge_probs'])
#                     merge_counts.append(avg_merge)
#             else:
#                 loss, logits = model(input_ids, labels)
            
#             # Backward
#             loss.backward()
            
#             # Gradient clipping
#             grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            
#             # Update
#             optimizer.step()
#             scheduler.step()
            
#             total_loss += loss.item()
            
#             # Update progress bar
#             pbar.set_postfix({
#                 'loss': f"{loss.item():.4f}",
#                 'lr': f"{optimizer.param_groups[0]['lr']:.2e}",
#                 'grad': f"{grad_norm:.2f}"
#             })

#         avg_train_loss = total_loss / len(train_loader)
#         train_ppl = math.exp(min(avg_train_loss, 20))

#         # Validation
#         model.eval()
#         val_loss = 0
#         with torch.no_grad():
#             for input_ids, labels in val_loader:
#                 input_ids = input_ids.to(device)
#                 labels = labels.to(device)
#                 loss, _ = model(input_ids, labels)
#                 val_loss += loss.item()

#         avg_val_loss = val_loss / len(val_loader)
#         val_ppl = math.exp(min(avg_val_loss, 20))

#         # Log
#         epoch_log = {
#             'epoch': epoch + 1,
#             'train_loss': avg_train_loss,
#             'train_ppl': train_ppl,
#             'val_loss': avg_val_loss,
#             'val_ppl': val_ppl,
#             'lr': optimizer.param_groups[0]['lr']
#         }
        
#         if merge_counts:
#             epoch_log['avg_merge_ratio'] = sum(merge_counts) / len(merge_counts)
        
#         log.append(epoch_log)

#         # Print
#         print(f"\nEpoch {epoch+1}/{args.epochs}")
#         print(f"  Train Loss: {avg_train_loss:.4f} | PPL: {train_ppl:.2f}")
#         print(f"  Val Loss:   {avg_val_loss:.4f} | PPL: {val_ppl:.2f}")
#         if merge_counts:
#             print(f"  Avg Merge Ratio: {epoch_log['avg_merge_ratio']:.2%}")

#         # Save best
#         if avg_val_loss < best_val_loss:
#             best_val_loss = avg_val_loss
#             torch.save(model.state_dict(), save_dir / 'best.pt')
#             print(f"  ✓ New best model saved!")

#         # Save checkpoint
#         torch.save({
#             'epoch': epoch + 1,
#             'model_state_dict': model.state_dict(),
#             'optimizer_state_dict': optimizer.state_dict(),
#             'val_loss': avg_val_loss,
#         }, save_dir / 'last.pt')

#     # Save log
#     with open(save_dir / 'log.json', 'w') as f:
#         json.dump(log, f, indent=2)
    
#     print(f"\nTraining completed!")
#     print(f"Best Val Loss: {best_val_loss:.4f} | PPL: {math.exp(best_val_loss):.2f}")
#     print(f"Results saved to {save_dir}")


# if __name__ == "__main__":
#     parser = argparse.ArgumentParser()
    
#     # Model
#     parser.add_argument('--model_type', type=str, default='dynamic',
#                        choices=['dynamic', 'standard', 'standard_mod'])
#     parser.add_argument('--d_model', type=int, default=256)
#     parser.add_argument('--n_layers', type=int, default=4)
#     parser.add_argument('--n_heads', type=int, default=4)
#     parser.add_argument('--dropout', type=float, default=0.1)
#     parser.add_argument('--temperature', type=float, default=1.0)
#     parser.add_argument('--capacity_factor', type=float, default=0.5)
    
#     # Data
#     parser.add_argument('--data_path', type=str, default='data/tiny')
#     parser.add_argument('--seq_length', type=int, default=128)
    
#     # Training
#     parser.add_argument('--batch_size', type=int, default=8)
#     parser.add_argument('--epochs', type=int, default=10)
#     parser.add_argument('--lr', type=float, default=3e-4)
    
#     # Output
#     parser.add_argument('--save_dir', type=str, default='results/dynamic')
    
#     args = parser.parse_args()
#     train(args)


"""
超快训练脚本 - 支持混合精度、梯度累积、多GPU
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
import argparse
from pathlib import Path
from tqdm import tqdm
import json
import math
import numpy as np
import time
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# 尝试导入混合精度训练
try:
    from torch.cuda.amp import autocast, GradScaler
    AMP_AVAILABLE = True
except ImportError:
    AMP_AVAILABLE = False

# 尝试导入deepspeed
try:
    import deepspeed
    DEEPSPEED_AVAILABLE = True
except ImportError:
    DEEPSPEED_AVAILABLE = False

from model import (
    DynamicMergeTransformer, 
    StandardTransformer, 
    StandardTransformerWithMoD,
    PAD_TOKEN
)

class OptimizedByteDataset(Dataset):
    """内存映射的字节数据集 - 极快版本"""
    def __init__(self, data_path, seq_length=128):
        self.seq_length = seq_length
        self.pad_token = PAD_TOKEN
        
        # 使用numpy内存映射
        import numpy as np
        self.data = np.load(data_path, mmap_mode='r')
        self.length = len(self.data)
        
        # 预计算所有可能的起始位置
        self.indices = []
        for i in range(self.length):
            if len(self.data[i]) >= seq_length:
                # 对于每个长序列，我们可以有多个起始位置
                max_start = len(self.data[i]) - seq_length
                for start in range(0, max_start + 1, seq_length // 2):  # 50%重叠
                    self.indices.append((i, start))
        
        if not self.indices:
            # 如果没有足够长的序列，使用padding
            for i in range(self.length):
                self.indices.append((i, 0))
    
    def __len__(self):
        return len(self.indices)
    
    def __getitem__(self, idx):
        seq_idx, start_idx = self.indices[idx]
        seq = self.data[seq_idx]
        
        # 获取序列
        if start_idx + self.seq_length <= len(seq):
            tokens = seq[start_idx:start_idx + self.seq_length]
        else:
            tokens = seq[start_idx:]
            # 需要padding
            padding_len = self.seq_length - len(tokens)
            if padding_len > 0:
                # 使用numpy进行padding
                tokens = np.pad(tokens, (0, padding_len), 
                              constant_values=self.pad_token)
        
        # 转换为torch tensor
        input_ids = torch.from_numpy(tokens.astype(np.int64)).long()
        labels = input_ids.clone()
        
        return input_ids, labels

def setup_training(args):
    """设置训练环境"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 启用CUDA优化
    if device.type == 'cuda':
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    
    print(f"Device: {device}")
    if device.type == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    
    return device

def create_model(args, device):
    """创建模型"""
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
    
    # 将模型移动到设备
    model.to(device)
    
    # 在DataParallel之前打印参数数量
    print(f"Model: {args.model_type}")
    print(f"Parameters: {model.count_params():,}")
    
    # 使用DataParallel（如果有多GPU）
    if torch.cuda.device_count() > 1 and not args.no_dp:
        print(f"Using {torch.cuda.device_count()} GPUs with DataParallel")
        model = nn.DataParallel(model)
    
    return model
    

def create_optimizer(model, args):
    """创建优化器"""
    # 分离参数：embedding和其他参数使用不同的学习率
    embedding_params = []
    other_params = []
    
    for name, param in model.named_parameters():
        if 'embedding' in name or 'lm_head' in name:
            embedding_params.append(param)
        else:
            other_params.append(param)
    
    optimizer = AdamW([
        {'params': embedding_params, 'lr': args.lr * 0.5},  # embedding学习率小一些
        {'params': other_params, 'lr': args.lr}
    ], weight_decay=0.01, betas=(0.9, 0.95))
    
    return optimizer

def train_epoch(model, train_loader, optimizer, scaler, device, epoch, args):
    """训练一个epoch - 优化版本"""
    model.train()
    total_loss = 0
    total_tokens = 0
    merge_ratios = []
    
    # 预热进度条
    pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs}")
    
    # 梯度累积的计数器
    accumulation_steps = args.accumulation_steps
    accumulation_counter = 0
    
    for batch_idx, (input_ids, labels) in enumerate(pbar):
        # 快速数据传输
        input_ids = input_ids.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        
        with autocast(enabled=args.amp):
            # Forward pass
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
                    merge_ratios.append(avg_merge)
            else:
                loss, logits = model(input_ids, labels)
        
        # 梯度累积
        loss = loss / accumulation_steps
        
        # Backward
        if args.amp:
            scaler.scale(loss).backward()
        else:
            loss.backward()
        
        accumulation_counter += 1
        
        # 每accumulation_steps步更新一次
        if accumulation_counter % accumulation_steps == 0:
            # 梯度裁剪
            if args.amp:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            
            optimizer.zero_grad()
            
            # 更新学习率
            if args.scheduler:
                args.scheduler.step()
        
        # 记录损失
        total_loss += loss.item() * accumulation_steps
        total_tokens += input_ids.numel()
        
        # 更新进度条
        if batch_idx % 10 == 0:
            current_loss = total_loss / (batch_idx + 1)
            tokens_per_sec = total_tokens / (time.time() - args.start_time)
            
            pbar.set_postfix({
                'loss': f"{current_loss:.4f}",
                'tok/s': f"{tokens_per_sec:.0f}",
                'mem': f"{torch.cuda.memory_allocated()/1e9:.1f}GB" if device.type == 'cuda' else 'CPU'
            })
        
        # 定期保存检查点
        if args.save_every and batch_idx % args.save_every == 0 and batch_idx > 0:
            checkpoint = {
                'epoch': epoch,
                'batch': batch_idx,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': total_loss / (batch_idx + 1),
            }
            torch.save(checkpoint, f"{args.save_dir}/checkpoint_ep{epoch}_batch{batch_idx}.pt")
    
    avg_loss = total_loss / len(train_loader)
    avg_merge_ratio = sum(merge_ratios) / len(merge_ratios) if merge_ratios else 0
    
    return avg_loss, avg_merge_ratio

@torch.no_grad()
def validate(model, val_loader, device, args):
    """验证"""
    model.eval()
    total_loss = 0
    
    for input_ids, labels in tqdm(val_loader, desc="Validating"):
        input_ids = input_ids.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        
        with autocast(enabled=args.amp):
            loss, _ = model(input_ids, labels)
        
        total_loss += loss.item()
    
    avg_loss = total_loss / len(val_loader)
    ppl = math.exp(min(avg_loss, 20))
    
    return avg_loss, ppl

def train(args):
    """主训练函数"""
    # 设置
    device = setup_training(args)
    args.start_time = time.time()
    
    # 数据加载
    print("Loading data...")
    train_data = OptimizedByteDataset(args.data_path + '/train.npy', args.seq_length)
    val_data = OptimizedByteDataset(args.data_path + '/val.npy', args.seq_length)
    
    # 优化DataLoader
    train_loader = DataLoader(
        train_data,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        prefetch_factor=2,
        persistent_workers=True if args.num_workers > 0 else False
    )
    
    val_loader = DataLoader(
        val_data,
        batch_size=args.batch_size * 2,  # 验证时可以使用更大的batch
        num_workers=min(4, args.num_workers),
        pin_memory=True
    )
    
    print(f"Train: {len(train_data):,} sequences")
    print(f"Val: {len(val_data):,} sequences")
    print(f"Batch size: {args.batch_size} × {args.accumulation_steps} = {args.batch_size * args.accumulation_steps}")
    
    # 模型
    model = create_model(args, device)
    
    # 优化器
    optimizer = create_optimizer(model, args)
    
    # 学习率调度器
    total_steps = len(train_loader) * args.epochs // args.accumulation_steps
    scheduler = CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=args.lr * 0.1)
    args.scheduler = scheduler
    
    # 混合精度
    scaler = GradScaler() if args.amp else None
    
    # 保存目录
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    
    # 训练日志
    log = []
    best_val_loss = float('inf')
    
    # 训练循环
    for epoch in range(args.epochs):
        print(f"\n{'='*60}")
        print(f"Epoch {epoch+1}/{args.epochs}")
        print(f"{'='*60}")
        
        # 训练
        train_loss, merge_ratio = train_epoch(
            model, train_loader, optimizer, scaler, device, epoch, args
        )
        
        train_ppl = math.exp(min(train_loss, 20))
        
        # 验证
        val_loss, val_ppl = validate(model, val_loader, device, args)
        
        # 记录
        epoch_log = {
            'epoch': epoch + 1,
            'train_loss': train_loss,
            'train_ppl': train_ppl,
            'val_loss': val_loss,
            'val_ppl': val_ppl,
            'merge_ratio': merge_ratio,
            'lr': optimizer.param_groups[0]['lr'],
            'time': time.time() - args.start_time
        }
        log.append(epoch_log)
        
        # 打印结果
        print(f"\nResults:")
        print(f"  Train Loss: {train_loss:.4f} | PPL: {train_ppl:.2f}")
        print(f"  Val Loss:   {val_loss:.4f} | PPL: {val_ppl:.2f}")
        if merge_ratio > 0:
            print(f"  Merge Ratio: {merge_ratio:.2%}")
        
        # 保存最佳模型
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), save_dir / 'best.pt')
            print(f"  ✓ New best model saved!")
        
        # 保存检查点
        torch.save({
            'epoch': epoch + 1,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'val_loss': val_loss,
            'log': log
        }, save_dir / 'latest.pt')
        
        # 保存日志
        with open(save_dir / 'log.json', 'w') as f:
            json.dump(log, f, indent=2)
        
        # 估计剩余时间
        if epoch > 0:
            avg_time_per_epoch = (time.time() - args.start_time) / (epoch + 1)
            remaining_epochs = args.epochs - (epoch + 1)
            remaining_time = avg_time_per_epoch * remaining_epochs
            print(f"\nETA: {remaining_time/3600:.1f} hours")
    
    print(f"\n{'='*60}")
    print(f"Training completed!")
    print(f"Best Val Loss: {best_val_loss:.4f} | PPL: {math.exp(best_val_loss):.2f}")
    print(f"Total time: {(time.time() - args.start_time)/3600:.1f} hours")
    print(f"Results saved to {save_dir}")
    print(f"{'='*60}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='超快字节级Transformer训练')
    
    # 模型配置
    parser.add_argument('--model_type', type=str, default='dynamic',
                       choices=['dynamic', 'standard', 'standard_mod'])
    parser.add_argument('--d_model', type=int, default=512)  # 增加维度
    parser.add_argument('--n_layers', type=int, default=6)
    parser.add_argument('--n_heads', type=int, default=8)
    parser.add_argument('--dropout', type=float, default=0.1)
    parser.add_argument('--temperature', type=float, default=1.0)
    parser.add_argument('--capacity_factor', type=float, default=0.25)
    
    # 数据配置
    parser.add_argument('--data_path', type=str, default='data/processed')
    parser.add_argument('--seq_length', type=int, default=256)  # 增加序列长度
    
    # 训练配置
    parser.add_argument('--batch_size', type=int, default=32)  # 大幅增加batch size
    parser.add_argument('--accumulation_steps', type=int, default=4)  # 梯度累积
    parser.add_argument('--epochs', type=int, default=8)
    parser.add_argument('--lr', type=float, default=6e-4)  # 更大的学习率
    
    # 优化配置
    parser.add_argument('--num_workers', type=int, default=8)  # 多进程数据加载
    parser.add_argument('--amp', action='store_true', default=True)  # 混合精度
    parser.add_argument('--no_dp', action='store_true', default=False)  # 禁用DataParallel
    
    # 保存配置
    parser.add_argument('--save_dir', type=str, default='results/fast_training')
    parser.add_argument('--save_every', type=int, default=1000)  # 每1000步保存检查点
    
    args = parser.parse_args()
    
    # 检查混合精度是否可用
    if args.amp and not AMP_AVAILABLE:
        print("Warning: AMP not available, disabling mixed precision training")
        args.amp = False
    
    print("="*60)
    print("超快字节级Transformer训练")
    print("="*60)
    print(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"配置: {vars(args)}")
    print("="*60)
    
    train(args)

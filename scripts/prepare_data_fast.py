#!/usr/bin/env python3
"""
高效数据预处理脚本 - 针对500M+数据优化
支持：内存映射、并行处理、多种格式输出
"""
import argparse
import numpy as np
import mmap
import os
from pathlib import Path
import concurrent.futures
from tqdm import tqdm
import pyarrow as pa
import pyarrow.parquet as pq
import pickle
import time
from typing import List, Tuple, Generator
import random
import pandas as pd

# 特殊token定义
PAD_TOKEN = 256
BOS_TOKEN = 257
EOS_TOKEN = 258
VOCAB_SIZE = 259  # 256 bytes + 3 special tokens

class FastByteProcessor:
    """高效字节处理器"""
    
    def __init__(self, chunk_size=100*1024*1024):  # 100MB chunks
        self.chunk_size = chunk_size
        
    def process_file(self, input_path: Path, output_dir: Path, 
                     seq_length: int = 256, format: str = 'npy'):
        """处理单个文件"""
        print(f"Processing {input_path} -> {output_dir}")
        
        # 获取文件大小
        file_size = input_path.stat().st_size
        print(f"File size: {file_size / (1024**3):.2f} GB")
        
        # 使用内存映射读取
        with open(input_path, 'rb') as f:
            # 内存映射
            with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
                # 并行处理
                sequences = self._process_chunks_parallel(mm, seq_length, file_size)
                
                # 保存
                if format == 'npy':
                    self._save_numpy(sequences, output_dir, "train.npy")
                elif format == 'parquet':
                    self._save_parquet(sequences, output_dir)
                elif format == 'bin':
                    self._save_binary(sequences, output_dir)
                else:
                    raise ValueError(f"Unknown format: {format}")
        
        print(f"✓ Processed {len(sequences):,} sequences")
        return len(sequences)
    
    def _process_chunks_parallel(self, mm: mmap.mmap, seq_length: int, 
                                file_size: int) -> List[np.ndarray]:
        """并行处理chunks"""
        num_chunks = max(1, file_size // self.chunk_size)
        chunk_size = file_size // num_chunks
        
        sequences = []
        
        # 使用线程池并行处理
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
            futures = []
            
            for i in range(num_chunks):
                start = i * chunk_size
                end = min((i + 1) * chunk_size, file_size)
                futures.append(
                    executor.submit(self._process_chunk, mm, start, end, seq_length)
                )
            
            # 收集结果
            for future in tqdm(concurrent.futures.as_completed(futures), 
                             total=len(futures), desc="Processing chunks"):
                chunk_sequences = future.result()
                sequences.extend(chunk_sequences)
        
        return sequences
    
    def _process_chunk(self, mm: mmap.mmap, start: int, end: int, 
                      seq_length: int) -> List[np.ndarray]:
        """处理一个chunk"""
        chunk_data = mm[start:end]
        
        # 转换为bytes
        bytes_data = bytearray(chunk_data)
        
        # 转换为UTF-8文本（处理可能的编码错误）
        try:
            text = bytes_data.decode('utf-8', errors='ignore')
        except:
            # 如果无法解码，直接使用bytes
            text = ""
        
        # 按行分割
        lines = text.split('\n')
        
        sequences = []
        for line in lines:
            if not line.strip():
                continue
            
            # 转换为byte序列
            byte_seq = self._text_to_bytes(line.strip())
            
            # 分割成固定长度的序列
            for i in range(0, len(byte_seq), seq_length):
                seq = byte_seq[i:i+seq_length]
                
                if len(seq) == seq_length:
                    sequences.append(np.array(seq, dtype=np.uint16))  # uint16 for special tokens
        
        return sequences
    
    def _text_to_bytes(self, text: str) -> List[int]:
        """文本转byte序列"""
        # 添加BOS
        bytes_list = [BOS_TOKEN]
        
        # 转换文本为bytes
        try:
            text_bytes = text.encode('utf-8')
            bytes_list.extend(text_bytes)
        except:
            # 如果编码失败，跳过
            pass
        
        # 添加EOS
        bytes_list.append(EOS_TOKEN)
        
        return bytes_list
    
    def _save_numpy(self, sequences: List[np.ndarray], output_dir: Path, filename="train.npy"):
        """保存为numpy格式"""
        output_dir.mkdir(parents=True, exist_ok=True)
        
        if not sequences:
            print("⚠️ Warning: No sequences to save")
            return
        
        # 合并所有序列
        print(f"Combining {len(sequences)} sequences into single array...")
        try:
            data_array = np.stack(sequences, axis=0)
            output_path = output_dir / filename
            np.save(output_path, data_array)
            print(f"✓ Saved {data_array.shape[0]} sequences to {output_path}")
            print(f"  Shape: {data_array.shape}")
        except Exception as e:
            print(f"Error saving numpy file: {e}")
            
            # 尝试分批保存
            batch_size = 10000
            for i in range(0, len(sequences), batch_size):
                batch = sequences[i:i+batch_size]
                try:
                    batch_array = np.stack(batch, axis=0)
                    output_path = output_dir / f"data_part_{i//batch_size:04d}.npy"
                    np.save(output_path, batch_array)
                    print(f"  Saved {len(batch)} sequences to {output_path}")
                except Exception as e2:
                    print(f"  Error saving batch {i}: {e2}")
    
    def _save_parquet(self, sequences: List[np.ndarray], output_dir: Path):
        """保存为Parquet格式（更高效）"""
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # 转换为PyArrow Table
        all_arrays = []
        for seq in sequences:
            all_arrays.append(seq)
        
        # 创建表
        table = pa.table({'tokens': all_arrays})
        
        # 保存为Parquet
        output_path = output_dir / 'data.parquet'
        pq.write_table(table, output_path, compression='snappy')
        print(f"✓ Saved {len(sequences):,} sequences to {output_path}")
    
    def _save_binary(self, sequences: List[np.ndarray], output_dir: Path):
        """保存为二进制格式（最快）"""
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # 创建二进制文件
        bin_path = output_dir / 'data.bin'
        idx_path = output_dir / 'data.idx'
        
        with open(bin_path, 'wb') as bin_file, open(idx_path, 'wb') as idx_file:
            offset = 0
            
            for seq in tqdm(sequences, desc="Writing binary"):
                # 写入数据
                seq_bytes = seq.tobytes()
                bin_file.write(seq_bytes)
                
                # 写入索引（位置，长度）
                idx_file.write(offset.to_bytes(8, 'little'))
                idx_file.write(len(seq).to_bytes(4, 'little'))
                
                offset += len(seq_bytes)
        
        print(f"✓ Binary data saved to {bin_path}")

def load_local_wikitext(data_dir: Path, max_sequences: int = None, seq_length: int = 256):
    """从本地parquet文件加载WikiText数据"""
    print(f"Loading WikiText data from local directory: {data_dir}")
    
    # 检查目录是否存在
    if not data_dir.exists():
        print(f"Error: Directory {data_dir} does not exist")
        return []
    
    # 查找parquet文件
    train_files = list(data_dir.glob("train-*.parquet"))
    valid_files = list(data_dir.glob("validation-*.parquet"))
    test_files = list(data_dir.glob("test-*.parquet"))
    
    print(f"Found {len(train_files)} train files, {len(valid_files)} validation files, {len(test_files)} test files")
    
    sequences = []
    total_chars = 0
    
    # 处理训练文件
    for file_idx, file_path in enumerate(train_files):
        print(f"Processing {file_path.name}...")
        
        try:
            # 读取parquet文件
            df = pd.read_parquet(file_path)
            
            # 检查是否有'text'列
            if 'text' not in df.columns:
                print(f"Warning: No 'text' column in {file_path}")
                continue
            
            # 处理每一行文本
            for idx, row in tqdm(df.iterrows(), total=len(df), desc=f"File {file_idx+1}"):
                text = str(row['text']).strip()
                
                # 跳过空行和标题行
                if not text or text.startswith("="):
                    continue
                
                # 转换为byte序列
                byte_seq = [BOS_TOKEN]
                try:
                    text_bytes = text.encode('utf-8', errors='ignore')
                    byte_seq.extend(text_bytes)
                    byte_seq.append(EOS_TOKEN)
                except:
                    continue
                
                total_chars += len(text)
                
                # 分割成固定长度的序列
                for i in range(0, len(byte_seq), seq_length):
                    seq = byte_seq[i:i+seq_length]
                    if len(seq) == seq_length:
                        sequences.append(np.array(seq, dtype=np.uint16))
                
                # 如果达到最大序列数限制，则停止
                if max_sequences and len(sequences) >= max_sequences:
                    break
            
            if max_sequences and len(sequences) >= max_sequences:
                print(f"Reached maximum of {max_sequences} sequences")
                break
                
        except Exception as e:
            print(f"Error processing {file_path}: {e}")
            continue
    
    print(f"\nTotal: {len(sequences)} sequences, {total_chars} characters")
    return sequences

def create_synthetic_data(output_dir: Path, seq_length: int, n_samples: int = 50000):
    """创建合成测试数据"""
    print(f"Generating synthetic data with {n_samples} samples...")
    
    patterns = [
        "the quick brown fox jumps over the lazy dog",
        "hello world this is a test message for dynamic merge",
        "repeating patterns should be merged automatically",
        "the cat in the hat sat on the mat",
        "artificial intelligence and machine learning",
        "dynamic token merging for efficient transformers",
        "byte level processing without tokenization",
        "attention is all you need for modern nlp"
    ]
    
    sequences = []
    
    for i in tqdm(range(n_samples), desc="Generating sequences"):
        # 随机组合模式
        n_patterns = random.randint(2, 5)
        text = " ".join(random.choices(patterns, k=n_patterns))
        
        # 转换为byte序列
        byte_seq = [BOS_TOKEN]
        byte_seq.extend(list(text.encode('utf-8')))
        byte_seq.append(EOS_TOKEN)
        
        # 分割
        for j in range(0, len(byte_seq), seq_length):
            seq = byte_seq[j:j+seq_length]
            if len(seq) == seq_length:
                sequences.append(np.array(seq, dtype=np.uint16))
    
    # 保存
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 合并所有序列
    if sequences:
        try:
            data_array = np.stack(sequences, axis=0)
            np.save(output_dir / 'train.npy', data_array)
            print(f"✓ Synthetic data saved: {len(sequences)} sequences")
            print(f"  Shape: {data_array.shape}")
        except Exception as e:
            print(f"Error stacking arrays: {e}")
            # 分批保存
            batch_size = 10000
            for i in range(0, len(sequences), batch_size):
                batch = sequences[i:i+batch_size]
                batch_array = np.stack(batch, axis=0)
                np.save(output_dir / f'train_part_{i//batch_size}.npy', batch_array)
    
    return len(sequences)

def create_tiny_test_data(output_dir: Path, seq_length: int = 256):
    """创建小测试数据集"""
    print("Creating tiny test dataset...")
    return create_synthetic_data(output_dir, seq_length, n_samples=1000)

def process_local_wikitext(args):
    """处理本地WikiText数据集"""
    print("处理本地WikiText数据集...")
    
    # 创建输出目录
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 确定本地数据目录
    local_data_dir = Path(args.local_data_dir) if args.local_data_dir else Path("./wikitext_data")
    
    # 从本地parquet文件加载数据
    if args.max_chars:
        # 根据字符数估算最大序列数
        avg_chars_per_sequence = args.seq_length * 0.8  # 估算
        max_sequences = int(args.max_chars / avg_chars_per_sequence)
    else:
        max_sequences = None
    
    sequences = load_local_wikitext(local_data_dir, max_sequences, args.seq_length)
    
    if not sequences:
        print("⚠️ No sequences loaded. Creating synthetic data instead...")
        return create_synthetic_data(output_dir, args.seq_length, n_samples=50000)
    
    # 保存数据
    processor = FastByteProcessor()
    processor._save_numpy(sequences, output_dir, "train.npy")
    
    # 如果还有空间，创建验证集
    if len(sequences) > 1000:
        # 取最后1000个序列作为验证集
        val_sequences = sequences[-1000:]
        processor._save_numpy(val_sequences, output_dir, "val.npy")
        print(f"✓ Validation set saved: {len(val_sequences)} sequences")
    
    return len(sequences)

def main():
    parser = argparse.ArgumentParser(description='高效数据预处理')
    parser.add_argument('--input', type=str, default=None,
                       help='输入文件路径（文本格式）')
    parser.add_argument('--dataset', type=str, default=None,
                       choices=['wikitext', 'synthetic', 'tiny', 'local_wikitext'],
                       help='使用内置数据集')
    parser.add_argument('--output_dir', type=str, default='./data/processed',
                       help='输出目录')
    parser.add_argument('--local_data_dir', type=str, default='./wikitext_data',
                       help='本地WikiText数据目录（包含parquet文件）')
    parser.add_argument('--seq_length', type=int, default=256,
                       help='序列长度')
    parser.add_argument('--format', type=str, default='npy',
                       choices=['npy', 'parquet', 'bin'],
                       help='输出格式')
    parser.add_argument('--max_chars', type=int, default=50000000,
                       help='最大字符数（50M）')
    parser.add_argument('--num_workers', type=int, default=8,
                       help='并行worker数量')
    parser.add_argument('--create_tiny', action='store_true',
                       help='创建小数据集用于测试')
    
    args = parser.parse_args()
    
    start_time = time.time()
    
    if args.dataset == 'local_wikitext':
        # 处理本地WikiText数据
        process_local_wikitext(args)
    
    elif args.dataset == 'wikitext':
        # 原来的在线版本（需要网络）
        try:
            from datasets import load_dataset
            print("处理在线WikiText数据集...")
            # 这里可以保留原来的在线处理代码
            # 但因为你不能联网，所以这部分不会执行
            print("⚠️ 在线版本需要网络连接，请使用 --dataset local_wikitext")
        except ImportError:
            print("Please install: pip install datasets")
            return
    
    elif args.dataset == 'synthetic':
        print("生成合成数据...")
        create_synthetic_data(Path(args.output_dir), seq_length=args.seq_length, n_samples=50000)
    
    elif args.dataset == 'tiny' or args.create_tiny:
        print("创建小测试数据集...")
        create_tiny_test_data(Path(args.output_dir), seq_length=args.seq_length)
    
    elif args.input:
        print(f"处理文件: {args.input}")
        processor = FastByteProcessor()
        processor.process_file(Path(args.input), Path(args.output_dir), 
                             seq_length=args.seq_length, format=args.format)
    
    else:
        print("错误：请指定 --input、--dataset 或 --create_tiny")
        print("可用选项:")
        print("  --dataset local_wikitext --local_data_dir ./wikitext_data (从本地parquet文件加载)")
        print("  --dataset synthetic (生成合成数据)")
        print("  --dataset tiny (生成小测试数据)")
        return
    
    elapsed = time.time() - start_time
    print(f"\n✅ 数据处理完成！耗时: {elapsed:.1f}秒")
    
    # 检查生成的文件
    print("\n检查生成的文件:")
    output_dir = Path(args.output_dir)
    if output_dir.exists():
        for file in output_dir.glob("*"):
            if file.is_file():
                size_mb = file.stat().st_size / (1024 * 1024)
                print(f"  {file.name}: {size_mb:.1f} MB")

if __name__ == '__main__':
    main()
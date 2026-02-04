"""
数据准备脚本
"""
import torch
from pathlib import Path
import argparse

# Constants
PAD_TOKEN = 256
BOS_TOKEN = 257
EOS_TOKEN = 258


def text_to_bytes(text):
    """文本转byte序列"""
    return [BOS_TOKEN] + list(text.encode('utf-8')) + [EOS_TOKEN]


def prepare_wikitext(data_dir="./data", tiny=False):
    """准备WikiText数据"""
    try:
        from datasets import load_dataset
    except ImportError:
        print("Please install: pip install datasets")
        return
    
    data_dir = Path(data_dir)
    
    # out_dir = data_dir / ("tiny" if tiny else "processed")
    out_dir = data_dir 
    data_dir.mkdir(parents=True, exist_ok=True)
    
    print("Loading WikiText-103...")
    dataset = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1")
    
    max_chars = 500_000 if tiny else 500_000_000
    
    for split in ["train", "validation", "test"]:
        sequences = []
        total_chars = 0
        
        print(f"Processing {split}...")
        for item in dataset[split]:
            text = item["text"].strip()
            if not text or text.startswith("="):
                continue
            
            byte_seq = text_to_bytes(text)
            if len(byte_seq) < 10:
                continue
            
            sequences.append(byte_seq)
            total_chars += len(text)
            
            if total_chars >= max_chars:
                break
        
        torch.save(sequences, out_dir / f"{split}.pt")
        print(f"  {split}: {len(sequences)} sequences, {total_chars:,} chars")


def prepare_synthetic(data_dir="./data", n_samples=2000):
    """生成合成数据用于快速测试"""
    import random
    random.seed(42)
    
    data_dir = Path(data_dir)
    out_dir = data_dir / "synthetic"
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # 测试模式
    patterns = [
        "the quick brown fox jumps over the lazy dog",
        "hello world this is a test message",
        "abcdefghijklmnopqrstuvwxyz",
        "aaaaabbbbbccccc repeating characters",  # 重复字符 - 应该被merge
        "the the the same same word",  # 重复词 - 应该被merge
        "programming is fun and interesting",
        "spaces   between   words",  # 多空格
        "1234567890 numbers",
    ]
    
    sequences = []
    for _ in range(n_samples):
        n_patterns = random.randint(1, 4)
        text = " ".join(random.choices(patterns, k=n_patterns))
        sequences.append(text_to_bytes(text))
    
    # Split
    n_train = int(n_samples * 0.8)
    n_val = int(n_samples * 0.1)
    
    torch.save(sequences[:n_train], out_dir / "train.pt")
    torch.save(sequences[n_train:n_train+n_val], out_dir / "validation.pt")
    torch.save(sequences[n_train+n_val:], out_dir / "test.pt")
    
    print(f"Synthetic data saved to {out_dir}")
    print(f"  Train: {n_train}, Val: {n_val}, Test: {n_samples-n_train-n_val}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="./data")
    parser.add_argument("--tiny", action="store_true")
    parser.add_argument("--synthetic", action="store_true")
    args = parser.parse_args()
    
    if args.synthetic:
        prepare_synthetic(args.data_dir)
    else:
        prepare_wikitext(args.data_dir, args.tiny)

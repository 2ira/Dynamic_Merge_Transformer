"""
Data Preparation Script
Download and preprocess OpenWebText
"""

from pathlib import Path
from datasets import load_dataset
from tqdm import tqdm


def prepare_openwebtext(data_dir="./data", max_chars=None):
    """
    准备 OpenWebText 数据集
    """
    data_dir = Path(data_dir)
    processed_dir = data_dir / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)

    print("Loading OpenWebText from HuggingFace...")
    dataset = load_dataset("openwebtext", split="train")

    splits = {
        "train": [],
        "val": [],
        "test": [],
    }

    # 简单切分（OpenWebText 没有官方 val/test）
    n = len(dataset)
    train_end = int(0.98 * n)
    val_end = int(0.99 * n)

    for i, item in tqdm(enumerate(dataset), total=n):
        text = item["text"].strip()
        if not text:
            continue

        if i < train_end:
            splits["train"].append(text)
        elif i < val_end:
            splits["val"].append(text)
        else:
            splits["test"].append(text)

        if max_chars:
            total_chars = sum(len(x) for x in splits["train"])
            if total_chars > max_chars:
                break

    for split, texts in splits.items():
        out_file = processed_dir / f"{split}.txt"
        print(f"Writing {split} to {out_file}")
        with open(out_file, "w", encoding="utf-8") as f:
            f.write("\n".join(texts))

        print(f"  {split}: {sum(len(t) for t in texts):,} chars")

    print("\n✅ OpenWebText preparation completed!")
    return processed_dir


def create_tiny_dataset(data_dir="./data", max_lines=2000):
    """
    Tiny dataset for fast debugging
    """
    data_dir = Path(data_dir)
    processed_dir = data_dir / "processed"
    tiny_dir = data_dir / "tiny"
    tiny_dir.mkdir(exist_ok=True)

    for split in ["train", "val"]:
        src = processed_dir / f"{split}.txt"
        dst = tiny_dir / f"{split}.txt"

        lines = []
        with open(src, "r", encoding="utf-8") as f:
            for i, line in enumerate(f):
                if i >= max_lines:
                    break
                lines.append(line.strip())

        with open(dst, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))

        print(f"Tiny {split}: {len(lines)} lines")

    print("\n✅ Tiny dataset created!")
    return tiny_dir


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="./data")
    parser.add_argument("--create_tiny", action="store_true")
    parser.add_argument("--max_chars", type=int, default=None,
                        help="Optional cap for quick experiments")
    args = parser.parse_args()

    prepare_openwebtext(args.data_dir, args.max_chars)

    if args.create_tiny:
        create_tiny_dataset(args.data_dir)

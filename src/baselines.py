"""
Baseline Models for Comparison
1. Standard Transformer (no merging)
2. Fixed Merge (similarity-based, fixed ratio)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from model import TransformerBlock, count_parameters


class StandardTransformer(nn.Module):
    """
    标准Transformer，不做任何merging
    用作baseline
    """
    def __init__(
        self,
        vocab_size,
        d_model=256,
        n_layers=4,
        n_heads=4,
        max_seq_len=512,
        dropout=0.1,
    ):
        super().__init__()
        self.d_model = d_model
        
        # Embeddings
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.position_embedding = nn.Embedding(max_seq_len, d_model)
        
        # Transformer blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, n_heads, dropout)
            for _ in range(n_layers)
        ])
        
        # Output
        self.output_norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        
        # 共享权重
        self.lm_head.weight = self.token_embedding.weight
        
        self.init_weights()
    
    def init_weights(self):
        nn.init.normal_(self.token_embedding.weight, std=0.02)
        nn.init.normal_(self.position_embedding.weight, std=0.02)
    
    def forward(self, input_ids, labels=None):
        batch_size, seq_len = input_ids.shape
        device = input_ids.device
        
        # Embeddings
        token_embeds = self.token_embedding(input_ids)
        positions = torch.arange(seq_len, device=device).unsqueeze(0)
        pos_embeds = self.position_embedding(positions)
        x = token_embeds + pos_embeds
        
        # Through blocks
        for block in self.blocks:
            x = block(x)
        
        # Output
        x = self.output_norm(x)
        logits = self.lm_head(x)
        
        # Loss
        loss = None
        if labels is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                labels.view(-1),
                reduction='mean'
            )
        
        return loss, logits
    
    def count_flops(self, seq_len):
        """估算FLOPs"""
        d = self.d_model
        n_layers = len(self.blocks)
        
        # 每层：Attention + FFN
        attn_flops = 2 * seq_len * seq_len * d
        ffn_flops = 2 * seq_len * d * (4 * d)
        
        total_flops = n_layers * (attn_flops + ffn_flops)
        
        return total_flops


class FixedMergeTransformer(nn.Module):
    """
    Fixed Merge Baseline
    每层固定merge一定比例的tokens（基于cosine similarity）
    """
    def __init__(
        self,
        vocab_size,
        d_model=256,
        n_layers=4,
        n_heads=4,
        max_seq_len=512,
        dropout=0.1,
        merge_ratio=0.5,  # 每层merge掉50%的tokens
    ):
        super().__init__()
        self.d_model = d_model
        self.merge_ratio = merge_ratio
        
        # Embeddings
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.position_embedding = nn.Embedding(max_seq_len, d_model)
        
        # Transformer blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, n_heads, dropout)
            for _ in range(n_layers)
        ])
        
        # Output
        self.output_norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.token_embedding.weight
        
        self.init_weights()
    
    def init_weights(self):
        nn.init.normal_(self.token_embedding.weight, std=0.02)
        nn.init.normal_(self.position_embedding.weight, std=0.02)
    
    def forward(self, input_ids, labels=None, return_merge_info=False):
        batch_size, seq_len = input_ids.shape
        device = input_ids.device
        
        # Embeddings
        token_embeds = self.token_embedding(input_ids)
        positions = torch.arange(seq_len, device=device).unsqueeze(0)
        pos_embeds = self.position_embedding(positions)
        x = token_embeds + pos_embeds
        
        # Padding mask
        key_padding_mask = torch.zeros(batch_size, seq_len, dtype=torch.bool, device=device)
        
        merge_info = {'sequence_lengths': [seq_len]}
        
        # Through blocks with fixed merging
        for layer_idx, block in enumerate(self.blocks):
            # Transformer block
            x = block(x, key_padding_mask=key_padding_mask)
            
            # Fixed merge (除了最后一层)
            if layer_idx < len(self.blocks) - 1:
                x, key_padding_mask = self.apply_fixed_merge(
                    x, key_padding_mask
                )
                if return_merge_info:
                    merge_info['sequence_lengths'].append(x.shape[1])
        
        # Output
        x = self.output_norm(x)
        logits = self.lm_head(x)
        
        # Loss
        loss = None
        if labels is not None:
            loss = self.compute_loss(logits, labels, key_padding_mask)
        
        if return_merge_info:
            return loss, logits, merge_info
        else:
            return loss, logits
    
    def apply_fixed_merge(self, x, key_padding_mask):
        """
        基于cosine similarity的固定merge
        每层merge掉merge_ratio比例的tokens
        """
        batch_size, seq_len, d_model = x.shape
        
        if seq_len <= 1:
            return x, key_padding_mask
        
        # 计算每对相邻tokens的cosine similarity
        left = x[:, :-1, :]   # [B, L-1, D]
        right = x[:, 1:, :]   # [B, L-1, D]
        
        # Cosine similarity
        left_norm = F.normalize(left, p=2, dim=-1)
        right_norm = F.normalize(right, p=2, dim=-1)
        similarity = (left_norm * right_norm).sum(dim=-1)  # [B, L-1]
        
        # 选择top-k个最相似的pairs来merge
        n_merges = max(1, int(seq_len * self.merge_ratio))
        
        merged_samples = []
        new_masks = []
        
        for b in range(batch_size):
            sample_x = x[b]
            sample_sim = similarity[b]
            sample_mask = key_padding_mask[b]
            
            # 找实际长度
            actual_len = seq_len - sample_mask.sum().item()
            
            if actual_len <= 1:
                merged_samples.append(sample_x)
                new_masks.append(sample_mask)
                continue
            
            # 选择top-k相似的pairs
            n_merges_actual = min(n_merges, actual_len - 1)
            _, top_indices = torch.topk(sample_sim[:actual_len-1], k=n_merges_actual)
            
            # Merge
            merged = self.merge_by_indices(
                sample_x[:actual_len],
                top_indices
            )
            
            # Pad
            merged_padded = torch.zeros(seq_len, d_model, device=x.device)
            merged_padded[:len(merged)] = merged
            
            new_mask = torch.ones(seq_len, dtype=torch.bool, device=x.device)
            new_mask[:len(merged)] = False
            
            merged_samples.append(merged_padded)
            new_masks.append(new_mask)
        
        merged_x = torch.stack(merged_samples)
        new_key_padding_mask = torch.stack(new_masks)
        
        return merged_x, new_key_padding_mask
    
    def merge_by_indices(self, tokens, merge_indices):
        """
        根据指定的indices merge tokens
        
        Args:
            tokens: [L, D]
            merge_indices: indices of pairs to merge
        """
        n = tokens.shape[0]
        merge_set = set(merge_indices.cpu().tolist())
        
        merged = []
        i = 0
        
        while i < n:
            if i == n - 1:
                merged.append(tokens[i])
                i += 1
            else:
                if i in merge_set:
                    # Merge i and i+1 (simple average)
                    merged_token = (tokens[i] + tokens[i+1]) / 2
                    merged.append(merged_token)
                    i += 2
                else:
                    merged.append(tokens[i])
                    i += 1
        
        return torch.stack(merged)
    
    def compute_loss(self, logits, labels, key_padding_mask):
        """简化的loss计算"""
        batch_size = logits.shape[0]
        
        total_loss = 0
        total_tokens = 0
        
        for b in range(batch_size):
            sample_logits = logits[b]
            sample_labels = labels[b]
            sample_mask = key_padding_mask[b]
            
            actual_len = (~sample_mask).sum().item()
            
            if actual_len == 0:
                continue
            
            valid_len = min(actual_len, len(sample_labels))
            
            loss = F.cross_entropy(
                sample_logits[:valid_len],
                sample_labels[:valid_len],
                reduction='sum'
            )
            
            total_loss += loss
            total_tokens += valid_len
        
        if total_tokens == 0:
            return torch.tensor(0.0, device=logits.device, requires_grad=True)
        
        return total_loss / total_tokens
    
    def count_flops(self, seq_len):
        """估算FLOPs"""
        d = self.d_model
        n_layers = len(self.blocks)
        
        total_flops = 0
        current_len = seq_len
        
        for layer_idx in range(n_layers):
            attn_flops = 2 * current_len * current_len * d
            ffn_flops = 2 * current_len * d * (4 * d)
            
            total_flops += attn_flops + ffn_flops
            
            # Fixed merge
            if layer_idx < n_layers - 1:
                current_len = int(current_len * (1 - self.merge_ratio))
        
        return total_flops


if __name__ == '__main__':
    print("Testing Baselines...")
    
    # Test Standard Transformer
    print("\n1. Standard Transformer")
    model_std = StandardTransformer(
        vocab_size=50257,
        d_model=256,
        n_layers=4,
    )
    params = count_parameters(model_std)
    print(f"Parameters: {params['total_M']:.2f}M")
    
    input_ids = torch.randint(0, 50257, (2, 32))
    labels = torch.randint(0, 50257, (2, 32))
    
    loss, logits = model_std(input_ids, labels)
    print(f"Output shape: {logits.shape}")
    print(f"Loss: {loss.item():.4f}")
    
    flops = model_std.count_flops(32)
    print(f"FLOPs: {flops / 1e9:.2f}G")
    
    # Test Fixed Merge
    print("\n2. Fixed Merge Transformer")
    model_fixed = FixedMergeTransformer(
        vocab_size=50257,
        d_model=256,
        n_layers=4,
        merge_ratio=0.5,
    )
    params = count_parameters(model_fixed)
    print(f"Parameters: {params['total_M']:.2f}M")
    
    loss, logits, merge_info = model_fixed(input_ids, labels, return_merge_info=True)
    print(f"Output shape: {logits.shape}")
    print(f"Loss: {loss.item():.4f}")
    print(f"Sequence lengths: {merge_info['sequence_lengths']}")
    
    flops = model_fixed.count_flops(32)
    print(f"FLOPs: {flops / 1e9:.2f}G")
    
    print("\n✅ Baselines test passed!")

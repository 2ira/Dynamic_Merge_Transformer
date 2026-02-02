"""
Dynamic Merge Transformer - Core Model
核心组件：Proxy + Dynamic Merge + Transformer
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class LightweightProxy(nn.Module):
    """
    轻量级Proxy网络
    输入：transformer block的输出 [B, n, d]
    输出：每对相邻tokens的merge probability [B, n-1]
    """
    def __init__(self, d_model, hidden_dim=128):
        super().__init__()
        self.d_model = d_model
        
        # 轻量级MLP：输入是两个相邻token的concat
        self.mlp = nn.Sequential(
            nn.Linear(2 * d_model, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, 1),  # 输出一个score
        )
        
    def forward(self, x):
        """
        Args:
            x: [batch, seq_len, d_model]
        Returns:
            merge_probs: [batch, seq_len-1] 每对相邻tokens的merge probability
        """
        batch_size, seq_len, d_model = x.shape
        
        if seq_len <= 1:
            return None  # 无法merge
        
        # 构造所有相邻pair
        left_tokens = x[:, :-1, :]   # [B, L-1, D]
        right_tokens = x[:, 1:, :]   # [B, L-1, D]
        
        # Concatenate
        pairs = torch.cat([left_tokens, right_tokens], dim=-1)  # [B, L-1, 2D]
        
        # 计算merge score
        scores = self.mlp(pairs).squeeze(-1)  # [B, L-1]
        
        # 转换为probability
        merge_probs = torch.sigmoid(scores)  # [B, L-1]
        
        return merge_probs


class TransformerBlock(nn.Module):
    """标准Transformer Block"""
    def __init__(self, d_model, n_heads, dropout=0.1):
        super().__init__()
        self.attention = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        
        # Feed-forward
        self.ff = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * d_model, d_model),
            nn.Dropout(dropout),
        )
        
    def forward(self, x, key_padding_mask=None):
        """
        Args:
            x: [batch, seq_len, d_model]
            key_padding_mask: [batch, seq_len] True表示padding位置
        """
        # Self-attention with residual
        attn_out, _ = self.attention(
            x, x, x,
            key_padding_mask=key_padding_mask,
            need_weights=False
        )
        x = self.norm1(x + attn_out)
        
        # Feed-forward with residual
        ff_out = self.ff(x)
        x = self.norm2(x + ff_out)
        
        return x


class DynamicMergeTransformer(nn.Module):
    """
    Dynamic Merge Transformer主模型
    支持learned token merging
    """
    def __init__(
        self,
        vocab_size,
        d_model=256,
        n_layers=4,
        n_heads=4,
        max_seq_len=512,
        dropout=0.1,
        use_proxy=True,  # 是否使用proxy（方便对比实验）
        merge_threshold=0.5,  # merge probability阈值
    ):
        super().__init__()
        self.d_model = d_model
        self.use_proxy = use_proxy
        self.merge_threshold = merge_threshold
        
        # Token embedding
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.position_embedding = nn.Embedding(max_seq_len, d_model)
        
        # Transformer blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, n_heads, dropout)
            for _ in range(n_layers)
        ])
        
        # Proxy modules (每个block后一个，除了最后一层)
        if use_proxy:
            self.proxies = nn.ModuleList([
                LightweightProxy(d_model)
                for _ in range(n_layers - 1)  # 最后一层不merge
            ])
        else:
            self.proxies = None
        
        # Output head
        self.output_norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        
        # 可选：共享embedding和output weights
        self.lm_head.weight = self.token_embedding.weight
        
        self.init_weights()
        
    def init_weights(self):
        """初始化权重"""
        nn.init.normal_(self.token_embedding.weight, std=0.02)
        nn.init.normal_(self.position_embedding.weight, std=0.02)
        
    def forward(self, input_ids, labels=None, return_merge_info=False):
        """
        Args:
            input_ids: [batch, seq_len]
            labels: [batch, seq_len] 用于计算loss
            return_merge_info: 是否返回merge信息（用于可视化）
        
        Returns:
            如果return_merge_info=False:
                loss (如果提供labels), logits
            如果return_merge_info=True:
                loss, logits, merge_info dict
        """
        batch_size, seq_len = input_ids.shape
        device = input_ids.device
        
        # 1. Embeddings
        token_embeds = self.token_embedding(input_ids)  # [B, L, D]
        positions = torch.arange(seq_len, device=device).unsqueeze(0)  # [1, L]
        pos_embeds = self.position_embedding(positions)  # [1, L, D]
        x = token_embeds + pos_embeds  # [B, L, D]
        
        # 2. 跟踪每个样本的实际长度（处理padding和merge）
        # 初始mask：全False（都是真实token）
        key_padding_mask = torch.zeros(batch_size, seq_len, dtype=torch.bool, device=device)
        
        # 3. 记录merge信息（用于可视化）
        merge_info = {
            'merge_decisions': [],  # 每层的merge decisions
            'sequence_lengths': [seq_len],  # 每层后的序列长度
        }
        
        # 4. 通过所有layers
        for layer_idx, block in enumerate(self.blocks):
            # Transformer block
            x = block(x, key_padding_mask=key_padding_mask)
            
            # Proxy merge (除了最后一层)
            if self.use_proxy and layer_idx < len(self.blocks) - 1:
                merge_probs = self.proxies[layer_idx](x)
                
                if merge_probs is not None:
                    # 执行merge
                    x, key_padding_mask, merge_decisions = self.apply_merge(
                        x, merge_probs, key_padding_mask
                    )
                    
                    # 记录
                    if return_merge_info:
                        merge_info['merge_decisions'].append(merge_decisions.cpu())
                        merge_info['sequence_lengths'].append(x.shape[1])
        
        # 5. Output
        x = self.output_norm(x)
        logits = self.lm_head(x)  # [B, final_len, vocab_size]
        
        # 6. 计算loss
        loss = None
        if labels is not None:
            # 注意：merge后序列长度可能变化，需要相应调整labels
            # 这里我们用最简单的方式：只对未padding的位置计算loss
            loss = self.compute_loss(logits, labels, key_padding_mask)
        
        if return_merge_info:
            return loss, logits, merge_info
        else:
            return loss, logits
    
    def apply_merge(self, x, merge_probs, key_padding_mask):
        """
        根据merge probabilities执行merge
        
        Args:
            x: [B, L, D]
            merge_probs: [B, L-1]
            key_padding_mask: [B, L]
        
        Returns:
            merged_x: [B, L', D] where L' <= L
            new_mask: [B, L']
            merge_decisions: [B, L-1] 实际的merge决策(0/1)
        """
        batch_size, seq_len, d_model = x.shape
        
        # 简化版本：对每个样本独立merge，然后pad
        merged_samples = []
        new_masks = []
        all_decisions = []
        
        for b in range(batch_size):
            sample_x = x[b]  # [L, D]
            sample_probs = merge_probs[b]  # [L-1]
            sample_mask = key_padding_mask[b]  # [L]
            
            # 找到实际长度（第一个padding的位置）
            actual_len = seq_len - sample_mask.sum().item()
            
            if actual_len <= 1:
                merged_samples.append(sample_x)
                new_masks.append(sample_mask)
                all_decisions.append(torch.zeros_like(sample_probs))
                continue
            
            # Merge
            merged, decisions = self.merge_single_sample(
                sample_x[:actual_len],
                sample_probs[:actual_len-1]
            )
            
            # Pad到原长度
            merged_padded = torch.zeros(seq_len, d_model, device=x.device)
            merged_padded[:len(merged)] = merged
            
            # 更新mask
            new_mask = torch.ones(seq_len, dtype=torch.bool, device=x.device)
            new_mask[:len(merged)] = False
            
            merged_samples.append(merged_padded)
            new_masks.append(new_mask)
            
            # Pad decisions
            decisions_padded = torch.zeros(seq_len - 1, device=x.device)
            decisions_padded[:len(decisions)] = decisions
            all_decisions.append(decisions_padded)
        
        # Stack
        merged_x = torch.stack(merged_samples)  # [B, L, D]
        new_key_padding_mask = torch.stack(new_masks)  # [B, L]
        merge_decisions = torch.stack(all_decisions)  # [B, L-1]
        
        return merged_x, new_key_padding_mask, merge_decisions
    
    def merge_single_sample(self, tokens, merge_probs):
        """
        Merge单个样本
        
        Args:
            tokens: [L, D]
            merge_probs: [L-1]
        
        Returns:
            merged_tokens: [L', D]
            decisions: [L-1] 0/1 binary decisions
        """
        n = tokens.shape[0]
        merged = []
        decisions = []
        i = 0
        
        while i < n:
            if i == n - 1:
                # 最后一个token
                merged.append(tokens[i])
                i += 1
            else:
                # 检查是否merge
                should_merge = merge_probs[i] > self.merge_threshold
                decisions.append(1.0 if should_merge else 0.0)
                
                if should_merge:
                    # Merge i and i+1
                    alpha = merge_probs[i]  # 使用probability作为weight
                    merged_token = alpha * tokens[i] + (1 - alpha) * tokens[i+1]
                    merged.append(merged_token)
                    i += 2  # Skip both
                else:
                    # Keep i
                    merged.append(tokens[i])
                    i += 1
        
        # Pad remaining decisions
        while len(decisions) < n - 1:
            decisions.append(0.0)
        
        return torch.stack(merged), torch.tensor(decisions, device=tokens.device)
    
    def compute_loss(self, logits, labels, key_padding_mask):
        """
        计算language modeling loss
        
        Args:
            logits: [B, L', vocab_size]
            labels: [B, L]  原始labels
            key_padding_mask: [B, L']
        """
        batch_size = logits.shape[0]
        
        # 简化版本：对每个样本分别计算loss
        total_loss = 0
        total_tokens = 0
        
        for b in range(batch_size):
            sample_logits = logits[b]  # [L', vocab]
            sample_labels = labels[b]  # [L]
            sample_mask = key_padding_mask[b]  # [L']
            
            # 找到实际长度
            actual_len = (~sample_mask).sum().item()
            
            if actual_len == 0:
                continue
            
            # 只取实际长度的部分
            # 注意：merge后长度可能<原长度，我们只对能对应的部分计算loss
            valid_len = min(actual_len, len(sample_labels))
            
            valid_logits = sample_logits[:valid_len]  # [valid_len, vocab]
            valid_labels = sample_labels[:valid_len]  # [valid_len]
            
            # Cross-entropy loss
            loss = F.cross_entropy(
                valid_logits,
                valid_labels,
                reduction='sum'
            )
            
            total_loss += loss
            total_tokens += valid_len
        
        if total_tokens == 0:
            return torch.tensor(0.0, device=logits.device, requires_grad=True)
        
        return total_loss / total_tokens
    
    def count_flops(self, seq_len):
        """
        估算FLOPs（用于对比）
        
        主要计算：
        - Attention: O(L² * d)
        - FFN: O(L * d²)
        - Proxy: O(L * d * h)
        """
        d = self.d_model
        n_layers = len(self.blocks)
        
        total_flops = 0
        current_len = seq_len
        
        for layer_idx in range(n_layers):
            # Attention
            attn_flops = 2 * current_len * current_len * d
            
            # FFN
            ffn_flops = 2 * current_len * d * (4 * d)
            
            # Proxy
            proxy_flops = 0
            if self.use_proxy and layer_idx < n_layers - 1:
                proxy_flops = 2 * current_len * d * 128  # hidden_dim=128
            
            total_flops += attn_flops + ffn_flops + proxy_flops
            
            # 假设每层压缩20%
            if self.use_proxy and layer_idx < n_layers - 1:
                current_len = int(current_len * 0.8)
        
        return total_flops


def count_parameters(model):
    """统计参数量"""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        'total': total,
        'trainable': trainable,
        'total_M': total / 1e6,
        'trainable_M': trainable / 1e6,
    }


if __name__ == '__main__':
    # 测试
    print("Testing DynamicMergeTransformer...")
    
    # 创建模型
    model = DynamicMergeTransformer(
        vocab_size=50257,
        d_model=256,
        n_layers=4,
        n_heads=4,
        use_proxy=True,
    )
    
    # 统计参数
    params = count_parameters(model)
    print(f"Parameters: {params['total_M']:.2f}M")
    
    # 测试forward
    batch_size = 2
    seq_len = 32
    input_ids = torch.randint(0, 50257, (batch_size, seq_len))
    labels = torch.randint(0, 50257, (batch_size, seq_len))
    
    loss, logits, merge_info = model(input_ids, labels, return_merge_info=True)
    
    print(f"Input shape: {input_ids.shape}")
    print(f"Output shape: {logits.shape}")
    print(f"Loss: {loss.item():.4f}")
    print(f"Sequence lengths per layer: {merge_info['sequence_lengths']}")
    
    # 估算FLOPs
    flops = model.count_flops(seq_len)
    print(f"Estimated FLOPs: {flops / 1e9:.2f}G")
    
    print("\n✅ Model test passed!")

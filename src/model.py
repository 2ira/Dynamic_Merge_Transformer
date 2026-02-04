"""
Use byte-model and mod
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

# Constants
PAD_TOKEN = 256
BOS_TOKEN = 257
EOS_TOKEN = 258
VOCAB_SIZE = 259

# Define exists if needed for MoD
def exists(val):
    return val is not None

class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads, dropout=0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True, dropout=dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model),
            nn.Dropout(dropout)
        )
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x, attn_mask=None):
        attn_out, _ = self.attn(x, x, x, need_weights=False, attn_mask=attn_mask)
        x = self.norm1(x + attn_out)
        ff_out = self.ff(x)
        x = self.norm2(x + ff_out)
        return x

class LightweightProxy(nn.Module):
    """
    Proxy网络 - 使用卷积感知相邻token关系
    输入: [B, L, D] -> 输出: [B, L-1,] (merge logits)
    """
    def __init__(self, d_model):
        super().__init__()
        #conv1D to check near token pairs
        self.conv = nn.Conv1d(d_model, 2, kernel_size=2, stride=1)  # [no-merge, merge] logits

    def forward(self, x):
        x = x.transpose(1, 2)  # [B, D, L]
        logits = self.conv(x)  # [B, 2, L-1]
        return logits.transpose(1, 2)  # [B, L-1, 2]

class MoD(nn.Module):
    def __init__(
        self,
        dim: int,
        capacity_factor: float = 0.50,
        transformer_block: nn.Module = None,
        aux_loss_on: bool = True,
    ):
        super().__init__()
        self.dim = dim
        self.capacity_factor = capacity_factor
        self.transformer_block = transformer_block
        self.aux_loss_on = aux_loss_on
        self.router = nn.Linear(dim, 1, bias=False)
        self.aux_router = nn.Sequential(
            nn.Linear(dim, dim // 2),
            nn.SiLU(),
            nn.Linear(dim // 2, 1),
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, s, d = x.shape
        device = x.device

        top_k = max(1, int(s * self.capacity_factor))
        # Router scores
        router_logits = self.router(x)  # [B, S, 1]
        # Select top-k tokens
        token_weights, token_index = torch.topk(
            router_logits, top_k, dim=1, sorted=False
        )

        # Selected
        selected_tokens, index = torch.sort(token_index, dim=1)

        # Select idx
        indices_expanded = selected_tokens.expand(-1, -1, self.dim)

        # Filtered topk tokens with capacity c
        filtered_x = torch.gather(
            input=x, dim=1, index=indices_expanded
        )

        # Filtered_x goes through the transformer block
        if self.transformer_block:
            x_out = self.transformer_block(filtered_x)
        else:
            x_out = filtered_x  # Dummy if no block

        # Softmax router weights
        token_weights = F.softmax(token_weights, dim=1)
        # Selecting router weight by idx
        r_weights = torch.gather(token_weights, dim=1, index=index)

        # Multiply by router weights
        xw_out = r_weights * x_out
        # Out
        out = torch.scatter_add(
            input=x, dim=1, index=indices_expanded, src=xw_out
        )

        # Aux loss
        if self.aux_loss_on and self.training:
            aux_loss = self.aux_loss(x, router_logits, selected_tokens)
            return out, aux_loss
        return out, torch.tensor(0.0, device=device)
    
    def aux_loss(
        self,
        x: torch.Tensor,
        router_logits: torch.Tensor,
        selected_tokens: torch.Tensor,
    ):
        b, s, d = x.shape
        router_targets = torch.zeros_like(router_logits).view(-1)
        router_targets[selected_tokens.view(-1)] = 1.0
        aux_router_logits = self.aux_router(
            x.detach().view(b * s, -1)
        )
        return F.binary_cross_entropy_with_logits(
            aux_router_logits.view(-1), router_targets
        )


class DynamicMergeTransformer(nn.Module):
    """
    Dynamic Merge Transformer
    
    架构流程:
    1. Embedding + Position
    2. For each layer (except last):
       - Transformer Block
       - Proxy预测merge
       - Compress (实际减少序列长度)
       - MoD (稀疏计算)
    3. Restore到原始长度
    4. LM Head预测
    """
    def __init__(self, d_model=256, n_layers=4, n_heads=4, dropout=0.1, 
                 temperature=1.0, capacity_factor=0.5):
        super().__init__()
        self.d_model = d_model
        self.n_layers = n_layers
        self.temperature = temperature
        
        # Embedding
        self.embedding = nn.Embedding(VOCAB_SIZE, d_model)
        self.pos_emb = nn.Embedding(1024, d_model)
        
        # Transformer blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, n_heads, dropout) 
            for _ in range(n_layers)
        ])
        
        # Proxy for merge decisions
        self.proxies = nn.ModuleList([
            LightweightProxy(d_model) 
            for _ in range(n_layers - 1)
        ])
        
        # MoD modules
        self.mods = nn.ModuleList([
            MoD(d_model, capacity_factor=capacity_factor, 
                transformer_block=TransformerBlock(d_model, n_heads, dropout))
            for _ in range(n_layers - 1)
        ])
        
        # 用于merge的可学习权重 (而不是简单平均)
        self.merge_transform = nn.Linear(d_model * 2, d_model)
        
        # Output
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, VOCAB_SIZE, bias=False)
        self.head.weight = self.embedding.weight  # Weight tying

    def get_dynamic_temp(self, epoch, total_epochs):
        """Curriculum learning: 温度从高到低"""
        progress = epoch / max(total_epochs - 1, 1)
        # 从temperature降到0.1
        return max(0.1, self.temperature * (1 - 0.9 * progress))

    def forward(self, input_ids, labels=None, return_merge_info=False, 
                epoch=0, total_epochs=10):
        B, L = input_ids.shape
        device = input_ids.device
        orig_L = L

        # Embedding
        x = self.embedding(input_ids)
        pos = torch.arange(L, device=device).unsqueeze(0).expand(B, -1)
        x = x + self.pos_emb(pos)

        # 记录merge信息
        merge_maps = []
        merge_probs_log = []
        seq_lens = [L]
        aux_losses = []
        router_logits_log = []

        curr_temp = self.get_dynamic_temp(epoch, total_epochs)

        for i in range(len(self.blocks)):
            # Transformer Block
            x = self.blocks[i](x)
            curr_L = x.shape[1]

            if i < len(self.blocks) - 1 and curr_L > 2:
                # 1. Proxy预测merge
                logits = self.proxies[i](x)  # [B, L-1, 2]
                probs = F.gumbel_softmax(logits, tau=curr_temp, hard=True, dim=-1)
                merge_mask = probs[..., 1]  # [B, L-1] 选择merge的概率
                
                if return_merge_info:
                    merge_probs_log.append(merge_mask.detach().cpu())
                
                # 2. Compress - 修复版，保持梯度
                x, merge_map = self.compress_with_grad(x, merge_mask)
                merge_maps.append(merge_map)
                seq_lens.append(x.shape[1])

                # 3. MoD
                mod_out, aux_loss = self.mods[i](x)
                x = mod_out
                aux_losses.append(aux_loss)
                
                if return_merge_info:
                    router_logits_log.append(self.mods[i].router(x).detach().cpu())

        # Restore到原始长度
        x = self.restore_with_grad(x, merge_maps, B, orig_L)

        # Output
        x = self.norm(x)
        logits = self.head(x)

        # Loss
        loss = None
        if labels is not None:
            shift_logits = logits[:, :-1, :].contiguous().view(-1, logits.size(-1))
            shift_labels = labels[:, 1:].contiguous().view(-1)
            lm_loss = F.cross_entropy(shift_logits, shift_labels, ignore_index=PAD_TOKEN)
            
            # Add aux loss
            if aux_losses:
                aux_loss_total = sum(aux_losses) / len(aux_losses)
                loss = lm_loss + 0.01 * aux_loss_total
            else:
                loss = lm_loss

        if return_merge_info:
            return loss, logits, {
                'seq_lens': seq_lens, 
                'merge_probs': merge_probs_log,
                'router_logits': router_logits_log,
                'temperature': curr_temp
            }
        return loss, logits

    def compress_with_grad(self, x, merge_mask):
        """
        压缩操作 - 修复版，保持梯度流
        
        Args:
            x: [B, L, D]
            merge_mask: [B, L-1] 每对的merge决策 (0或1, 来自Gumbel-Softmax hard)
        
        Returns:
            new_x: [B, L', D] 压缩后的序列
            merge_map: 用于restore的映射信息
        """
        B, L, D = x.shape
        device = x.device

        # 处理连续merge：如果位置i merge了，位置i+1不能再作为merge的起点
        with torch.no_grad():
            clean_mask = merge_mask.clone()
            for j in range(1, L - 1):
                # 如果前一个位置merge了，当前位置不能merge
                clean_mask[:, j] = clean_mask[:, j] * (1 - clean_mask[:, j-1])

        # 计算merged tokens
        # merged_token = transform(concat(x[i], x[i+1]))
        pairs = torch.cat([x[:, :-1], x[:, 1:]], dim=-1)  # [B, L-1, 2D]
        merged_features = self.merge_transform(pairs)  # [B, L-1, D]

        # 构建新序列（保持梯度）
        new_x_list = []
        map_list = []

        for b in range(B):
            mask = clean_mask[b]  # [L-1]
            tokens = x[b]  # [L, D]
            merged = merged_features[b]  # [L-1, D]
            
            new_tokens = []
            curr_map = []
            i = 0
            
            while i < L:
                if i < L - 1 and mask[i] > 0.5:
                    # Merge: 使用学习到的变换
                    new_tokens.append(merged[i])
                    curr_map.append([i, i + 1])
                    i += 2
                else:
                    # Keep original
                    new_tokens.append(tokens[i])
                    curr_map.append([i])
                    i += 1
            
            new_x_list.append(torch.stack(new_tokens))
            map_list.append(curr_map)

        # Pad to same length (保持梯度的方式)
        max_len = max(t.shape[0] for t in new_x_list)
        
        # 使用pad_sequence或者cat来保持梯度
        padded_tensors = []
        for t in new_x_list:
            if t.shape[0] < max_len:
                padding = torch.zeros(max_len - t.shape[0], D, device=device)
                t = torch.cat([t, padding], dim=0)
            padded_tensors.append(t)
        
        padded_x = torch.stack(padded_tensors)  # [B, max_len, D]
        
        return padded_x, map_list

    def restore_with_grad(self, x, merge_maps, B, orig_L):
        """
        恢复操作 - 修复版，保持梯度流
        
        将压缩的序列恢复到原始长度
        """
        current_x = x
        device = x.device

        # 反向遍历merge_maps
        for merge_map in reversed(merge_maps):
            restored_list = []
            
            for b in range(B):
                curr_map = merge_map[b]
                src_tokens = current_x[b]  # [curr_L, D]
                restored = []
                
                for idx, orig_indices in enumerate(curr_map):
                    vec = src_tokens[idx]
                    # 合并的位置广播回去
                    for _ in orig_indices:
                        restored.append(vec)
                
                restored_list.append(torch.stack(restored))

            # 找最大长度并pad
            max_len = max(t.shape[0] for t in restored_list)
            
            padded_tensors = []
            for t in restored_list:
                if t.shape[0] < max_len:
                    padding = torch.zeros(max_len - t.shape[0], self.d_model, device=device)
                    t = torch.cat([t, padding], dim=0)
                padded_tensors.append(t)
            
            current_x = torch.stack(padded_tensors)

        # 确保输出长度正确
        if current_x.shape[1] != orig_L:
            if current_x.shape[1] > orig_L:
                current_x = current_x[:, :orig_L, :]
            else:
                padding = torch.zeros(B, orig_L - current_x.shape[1], self.d_model, device=device)
                current_x = torch.cat([current_x, padding], dim=1)

        return current_x

    def count_flops(self, seq_len, merge_ratio=0.3, capacity_factor=0.5):
        """估算FLOPs"""
        d = self.d_model
        flops = 0
        curr_len = seq_len
        
        for i in range(len(self.blocks)):
            # Main block FLOPs
            attn_flops = 2 * curr_len * curr_len * d  # Attention
            ff_flops = 2 * curr_len * d * (4 * d)  # FFN
            flops += attn_flops + ff_flops
            
            if i < len(self.blocks) - 1:
                # After merge, length reduces
                curr_len = int(curr_len * (1 - merge_ratio))
                curr_len = max(curr_len, 1)
                
                # MoD block FLOPs (only processes top-k)
                mod_k = max(1, int(curr_len * capacity_factor))
                mod_attn = 2 * mod_k * mod_k * d
                mod_ff = 2 * mod_k * d * (4 * d)
                flops += mod_attn + mod_ff
        
        return flops
    
    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)



class StandardTransformer(nn.Module):
    def __init__(self, d_model=256, n_layers=4, n_heads=4, dropout=0.1):
        super().__init__()
        self.embedding = nn.Embedding(259, d_model)
        self.pos_emb = nn.Embedding(1024, d_model)
        self.blocks = nn.ModuleList([TransformerBlock(d_model, n_heads, dropout) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 259, bias=False)
        self.head.weight = self.embedding.weight

    def forward(self, input_ids, labels=None):
        B, L = input_ids.shape
        device = input_ids.device

        x = self.embedding(input_ids)
        pos = torch.arange(L, device=device).unsqueeze(0)
        x += self.pos_emb(pos)

        for block in self.blocks:
            x = block(x)

        x = self.norm(x)
        logits = self.head(x)

        loss = None
        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous().view(-1, logits.size(-1))
            shift_labels = labels[..., 1:].contiguous().view(-1)
            loss = F.cross_entropy(shift_logits, shift_labels, ignore_index=256)

        return loss, logits
    
    def count_flops(self, seq_len):
        d = self.d_model
        flops = 0
        for _ in range(len(self.blocks)):
            attn_flops = 2 * seq_len**2 * d
            ff_flops = 2 * seq_len * d * (4 * d)
            flops += attn_flops + ff_flops
        return flops

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class StandardTransformerWithMoD(nn.Module):
    """
    标准Transformer + MoD (无merge)
    用于对比: merge是否让MoD计算图更dense
    """
    def __init__(self, d_model=256, n_layers=4, n_heads=4, dropout=0.1, 
                 capacity_factor=0.5):
        super().__init__()
        self.d_model = d_model
        self.n_layers = n_layers
        
        self.embedding = nn.Embedding(VOCAB_SIZE, d_model)
        self.pos_emb = nn.Embedding(1024, d_model)
        
        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, n_heads, dropout) 
            for _ in range(n_layers)
        ])
        
        # MoD for each layer except last
        self.mods = nn.ModuleList([
            MoD(d_model, capacity_factor=capacity_factor,
                transformer_block=TransformerBlock(d_model, n_heads, dropout))
            for _ in range(n_layers - 1)
        ])
        
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, VOCAB_SIZE, bias=False)
        self.head.weight = self.embedding.weight

    def forward(self, input_ids, labels=None, return_merge_info=False, **kwargs):
        B, L = input_ids.shape
        device = input_ids.device

        x = self.embedding(input_ids)
        pos = torch.arange(L, device=device).unsqueeze(0)
        x = x + self.pos_emb(pos)

        aux_losses = []
        router_logits_log = []

        for i, block in enumerate(self.blocks):
            x = block(x)
            
            if i < len(self.mods):
                mod_out, aux_loss = self.mods[i](x)
                x = mod_out
                aux_losses.append(aux_loss)
                
                if return_merge_info:
                    router_logits_log.append(self.mods[i].router(x).detach().cpu())

        x = self.norm(x)
        logits = self.head(x)

        loss = None
        if labels is not None:
            shift_logits = logits[:, :-1, :].contiguous().view(-1, logits.size(-1))
            shift_labels = labels[:, 1:].contiguous().view(-1)
            lm_loss = F.cross_entropy(shift_logits, shift_labels, ignore_index=PAD_TOKEN)
            
            if aux_losses:
                aux_loss_total = sum(aux_losses) / len(aux_losses)
                loss = lm_loss + 0.01 * aux_loss_total
            else:
                loss = lm_loss

        if return_merge_info:
            return loss, logits, {
                'router_logits': router_logits_log,
                'seq_lens': [L] * (len(self.mods) + 1)  # 无压缩，长度不变
            }
        return loss, logits
    
    def count_flops(self, seq_len, capacity_factor=0.5):
        d = self.d_model
        flops = 0
        for i in range(len(self.blocks)):
            attn_flops = 2 * seq_len * seq_len * d
            ff_flops = 2 * seq_len * d * (4 * d)
            flops += attn_flops + ff_flops
            
            if i < len(self.mods):
                mod_k = max(1, int(seq_len * capacity_factor))
                mod_attn = 2 * mod_k * mod_k * d
                mod_ff = 2 * mod_k * d * (4 * d)
                flops += mod_attn + mod_ff
        return flops
    
    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


import torch
import torch.nn as nn

class RoPE(nn.Module):
  def __init__(self, theta: float, d_k: int, max_seq_len: int, device=None):
    super().__init__()
    self.d_k = d_k
    self.theta = theta
    self.max_seq_len = max_seq_len
    self.device = device

    # 1. 计算频率项 indices: 2 * [0, 1, ..., d_k/2 - 1]
    indices = torch.arange(0, d_k, 2, device=device).float()

    # 2. 计算分母: theta^(indices / d_k)
    inv_freq = 1.0 / (theta ** (indices / d_k))

    # 3. 计算所有位置的 position indices: [0, 1, ..., max_seq_len - 1]
    t = torch.arange(max_seq_len, device=device).float()

    # 4. 外积得到 theta 矩阵 (max_seq_len, d_k/2)
    # einsum('i, j -> i j') 相当于把 t 列向量乘上 inv_freq 行向量
    freqs = torch.einsum('i, j -> i j', t, inv_freq)
    
    self.register_buffer("cos", torch.cos(freqs).unsqueeze(-1), persistent=False) # (max_seq_len, d_k//2, 1)
    self.register_buffer("sin", torch.sin(freqs).unsqueeze(-1), persistent=False)


  def forward(self, x, token_positions):
    cos = self.cos[token_positions].unsqueeze(2)
    sin = self.sin[token_positions].unsqueeze(2)
    x_paired = x.view(*x.shape[:-1], -1, 2) # 拆分 d_k -> (d_k//2, 2)

    x_interleaved = torch.empty_like(x_paired)
    x_interleaved[..., 0] = -x_paired[..., 1]
    x_interleaved[..., 1] = x_paired[..., 0]
    # x_interleaved: [[-x2, x1], [-x4, x3]...]
    out = x_paired * cos + x_interleaved * sin

    return out.flatten(-2)


import torch
import torch.nn as nn
import math
import torch.cuda.nvtx as nvtx
from cs336_basics.linear import Linear
from einops import rearrange
from cs336_basics.RoPE import RoPE
from cs336_basics.RMSNorm import RMSNorm
from cs336_basics.ffn import FeedForwardNetwork
from cs336_basics.embedding import Embedding

@nvtx.range("softmax")
def softmax(x: torch.Tensor, i: int=-1):
  max_elem = x.max(dim=i, keepdim=True).values
  x = x - max_elem
  z = torch.exp(x)
  sum_z = torch.sum(z, dim=i, keepdim=True)
  return z / sum_z

@nvtx.range("scaled dot product attention")
def scaled_dot_product_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask):
  d_k = q.shape[-1]
  # q: (..., seq_q, d_k)
  # k: (..., seq_q, d_k)
  # v: (..., seq_q, d_v)
  q_k = torch.einsum('... i d, ... j d -> ... i j', q, k) / math.sqrt(d_k)
  if mask is not None:
    mask = mask.to(q.device)
    q_k = q_k.masked_fill(mask == False, -1e10)
    
  z = softmax(q_k, -1)
  return torch.einsum('... i j, ... j k -> ... i k', z, v)

class Softmax(nn.Module):
  def __init__(self, *args, **kwargs):
    super().__init__(*args, **kwargs)

  def forward(self, x: torch.Tensor, i: int):
    return softmax(x, i)

class CasualMultiHeadAttention(nn.Module):
  def __init__(self, d_model: int, num_heads: int, max_seq_len: int, theta: float, use_rope=False, *args, **kwargs):
    super().__init__(*args, **kwargs)
    self.d_model = d_model
    self.num_heads = num_heads
    self.d_k = d_model // num_heads
    self.d_v = d_model // num_heads

    self.w_q = Linear(d_model, self.d_k * num_heads)
    self.w_k = Linear(d_model, self.d_k * num_heads)
    self.w_v = Linear(d_model, self.d_v * num_heads)
    self.w_o = Linear(self.d_v * num_heads, d_model)
    
    self.use_rope = use_rope
    if use_rope:
      self.rope = RoPE(theta, self.d_k, max_seq_len)

  def forward(self, x, token_positions=None):
    seq_len = x.shape[-2]

    if token_positions is None:
      token_positions = torch.arange(0, seq_len).view(1, -1)

    q = self.w_q(x)
    k = self.w_k(x)
    v = self.w_v(x)

    q = rearrange(q, '... s (h d) -> ... s h d', h=self.num_heads)
    k = rearrange(k, '... s (h d) -> ... s h d', h=self.num_heads)
    v = rearrange(v, '... s (h d) -> ... s h d', h=self.num_heads)

    if self.use_rope:
      q = self.rope(q, token_positions)
      k = self.rope(k, token_positions)

    q = rearrange(q, 'b s h d -> b h s d')
    k = rearrange(k, 'b s h d -> b h s d')
    v = rearrange(v, 'b s h d -> b h s d')

    mask = torch.arange(0, seq_len).reshape(-1, 1) < torch.arange(0, seq_len).reshape(1, -1)
    mask = ~mask

    with nvtx.range("computing attention scores"):
      attn = scaled_dot_product_attention(q, k, v, mask)
    
    out = rearrange(attn, '... h s d -> ... s (h d)')
    return self.w_o(out)

class TransformerBlock(nn.Module):
  def __init__(self, d_model, num_heads, d_ff, max_seq_len, theta, *args, **kwargs):
    super().__init__(*args, **kwargs)
    self.d_model = d_model
    self.num_heads = num_heads
    self.d_ff = d_ff
    self.max_seq_len = max_seq_len
    self.theta = theta

    self.norm1 = RMSNorm(d_model)
    self.norm2 = RMSNorm(d_model)

    self.attn = CasualMultiHeadAttention(d_model, num_heads, max_seq_len, theta, use_rope=True)
    self.ffn = FeedForwardNetwork(d_model, d_ff)

  def forward(self, x):
    with nvtx.range("attention layer"):
      x_norm1 = self.norm1(x)
      x_attn = self.attn(x_norm1)
      x = x + x_attn

    with nvtx.range("Feed Forward Network"):
      x_norm2 = self.norm2(x)
      x_ffn = self.ffn(x_norm2)
      x = x + x_ffn

    return x

class TransformerLM(nn.Module):
  def __init__(self, vocab_size, context_length, num_layers, d_model, d_ff, num_heads,
               rope_theta,  *args, **kwargs):
    super().__init__(*args, **kwargs)
    self.vocab_size = vocab_size
    self.context_length = context_length
    self.num_layers = num_layers
    self.d_ff = d_ff

    self.token_embedding = Embedding(vocab_size, d_model)
    self.layers = nn.ModuleList([
        TransformerBlock(d_model, num_heads, self.d_ff, context_length, rope_theta) 
        for _ in range(num_layers)
    ])

    self.final_norm = RMSNorm(d_model)
    self.output_projection = Linear(d_model, vocab_size)

  def forward(self, x):
    with nvtx.range("Embedding layer"):
      x = self.token_embedding(x)
    
    for i, layer in enumerate(self.layers):
      with nvtx.range(f"Layer {i}"):
        x = layer(x)

    with nvtx.range("Output projection"):
      x = self.final_norm(x)
      x = self.output_projection(x)
    # x = softmax(x, -1)
    return x
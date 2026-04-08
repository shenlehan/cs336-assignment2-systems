import triton
import triton.language as tl
import torch
import torch.nn.functional as F
import math
from einops import rearrange

@triton.jit
def flash_fwd_kernel(
  Q_ptr, K_ptr, V_ptr,
  O_ptr, L_ptr,
  stride_qb, stride_qq, stride_qd,
  stride_kb, stride_kk, stride_kd,
  stride_vb, stride_vk, stride_vd,
  stride_ob, stride_oq, stride_od,
  stride_lb, stride_lq,
  N_QUERIES, N_KEYS,
  scale,
  D: tl.constexpr,
  Q_TILE_SIZE: tl.constexpr,
  K_TILE_SIZE: tl.constexpr,
  IS_CAUSAL: tl.constexpr
):
  query_tile_idx = tl.program_id(0)
  batch_idx = tl.program_id(1)

  Q_block_ptr = tl.make_block_ptr(
    Q_ptr + batch_idx * stride_qb,
    shape=(N_QUERIES, D),
    strides=(stride_qq, stride_qd),
    offsets=(query_tile_idx * Q_TILE_SIZE, 0),
    block_shape=(Q_TILE_SIZE, D),
    order=(1, 0)
  )

  K_block_ptr = tl.make_block_ptr(
    K_ptr + batch_idx * stride_kb,
    shape=(N_KEYS, D),
    strides=(stride_kk, stride_kd),
    offsets=(0, 0),
    block_shape=(K_TILE_SIZE, D),
    order=(1, 0)
  )

  V_block_ptr = tl.make_block_ptr(
    V_ptr + batch_idx * stride_vb,
    shape=(N_KEYS, D),
    strides=(stride_vk, stride_vd),
    offsets=(0, 0),
    block_shape=(K_TILE_SIZE, D),
    order=(1, 0)
  )

  O_block_ptr = tl.make_block_ptr(
    O_ptr + batch_idx * stride_ob,
    shape=(N_QUERIES, D),
    strides=(stride_oq, stride_od),
    offsets=(query_tile_idx * Q_TILE_SIZE, 0),
    block_shape=(Q_TILE_SIZE, D),
    order=(1, 0)
  )

  L_block_ptr = tl.make_block_ptr(
    L_ptr + batch_idx * stride_lb,
    shape=(N_QUERIES, ),
    offsets=(query_tile_idx * Q_TILE_SIZE, ),
    strides=(stride_lq, ),
    block_shape=(Q_TILE_SIZE, ),
    order=(0,)
  )

  q = tl.load(Q_block_ptr, boundary_check=(0, 1), padding_option="zero") # (Q_TILE_SIZE, D)
  o = tl.zeros((Q_TILE_SIZE, D), dtype=tl.float32) # (K_TILE_SIZE, D)
  m = tl.full((Q_TILE_SIZE, ), -float('Inf'), dtype=tl.float32)
  p = tl.zeros((Q_TILE_SIZE, K_TILE_SIZE), dtype=tl.float32)
  l = tl.zeros((Q_TILE_SIZE, ), dtype=tl.float32)

  offs_q = query_tile_idx * Q_TILE_SIZE + tl.arange(0, Q_TILE_SIZE)

  for j in range(tl.cdiv(N_KEYS, K_TILE_SIZE)):
    k = tl.load(K_block_ptr, boundary_check=(0, 1), padding_option="zero")
    v = tl.load(V_block_ptr, boundary_check=(0, 1), padding_option="zero") # (K_TILE_SIZE, D)
    s = tl.dot(q, tl.trans(k)) * scale # (Q_TILE_SIZE, K_TILE_SIZE)

    if IS_CAUSAL:
      offs_k = j * K_TILE_SIZE + tl.arange(0, K_TILE_SIZE)
      mask = offs_q[:, None] >= offs_k[None, :]
      s = tl.where(mask, s, float("-inf"))

    m_new = tl.maximum(m, tl.max(s, axis=1)) # (Q_TILE_SIZE, )
    p = tl.exp(s - m_new[:, None]) # (Q_TILE_SIZE, K_TILE_SIZE)
    l = tl.exp(m - m_new) * l + tl.sum(p, axis=1) # (Q_TILE_SIZE, )

    o = tl.exp(m - m_new)[:, None] * o + tl.dot(p.to(v.dtype), v) # (Q_TILE_SIZE, D)
    
    m = m_new
    K_block_ptr = K_block_ptr.advance((K_TILE_SIZE, 0))
    V_block_ptr = V_block_ptr.advance((K_TILE_SIZE, 0))
    
  o = (1.0 / l[:, None]) * o # (Q_TILE_SIZE, D)
  l = m + tl.log(l)
  tl.store(O_block_ptr, o.to(O_ptr.dtype.element_ty), boundary_check=(0, 1))
  tl.store(L_block_ptr, l, boundary_check=(0, ))

@torch.compile
def flash_bwd(ctx, grad_outputs):
  Q, K, V, O, L = ctx.saved_tensors
  is_causal = ctx.is_causal
  
  head_dim = Q.shape[-1]
  scale = 1.0 / math.sqrt(head_dim)
  D_vec = torch.sum(grad_outputs * O, dim=-1, keepdim=True)

  S = (Q @ K.mT) * scale
  if is_causal:
    mask = torch.triu(torch.ones(S.shape[-2], S.shape[-1], device=S.device), diagonal=1).bool()
    S.masked_fill_(mask, -1e6)
  P = torch.exp(S - L.unsqueeze(-1))

  dV = P.mT @ grad_outputs 
  dP = grad_outputs @ V.mT
  dS = P * (dP - D_vec)
  dQ = (dS @ K) * scale
  dK = (dS.mT @ Q) * scale

  return dQ, dK, dV


class FlashAttentionTritonFunc(torch.autograd.Function):
  @staticmethod
  def forward(ctx, Q, K, V, is_causal=False):
    q_shape = Q.shape
    k_shape = K.shape
    v_shape = V.shape

    D = Q.shape[-1]
    assert K.shape[-1] == D, "Query/Key Dimension not match"
    assert Q.is_contiguous(), "Our pointer arithmetic will assume contiguous Q"
    assert K.is_contiguous(), "Our pointer arithmetic will assume contiguous K"
    assert V.is_contiguous(), "Our pointer arithmetic will assume contiguous V"

    Q = rearrange(Q, "... s d -> (...) s d")
    K = rearrange(K, "... s d -> (...) s d")
    V = rearrange(V, "... s d -> (...) s d")

    N_QUERIES = Q.shape[-2]
    N_KEYS = K.shape[-2]
    scale = 1.0 / math.sqrt(D)
    batch_size = Q.shape[0]

    ctx.Q_TILE_SIZE = triton.next_power_of_2(D)
    ctx.K_TILE_SIZE = triton.next_power_of_2(D)
    ctx.q_shape = q_shape
    ctx.k_shape = k_shape
    ctx.v_shape = v_shape

    O = torch.empty((Q.shape), device=Q.device, dtype=torch.float32)
    L = torch.empty((Q.shape[0], Q.shape[1]), device=Q.device, dtype=torch.float32)

    flash_fwd_kernel[(triton.cdiv(N_QUERIES, ctx.Q_TILE_SIZE), batch_size)](
      Q, K, V,
      O, L,
      Q.stride(0), Q.stride(1), Q.stride(2),
      K.stride(0), K.stride(1), K.stride(2),
      V.stride(0), V.stride(1), V.stride(2),
      O.stride(0), O.stride(1), O.stride(2),
      L.stride(0), L.stride(1),
      N_QUERIES, N_KEYS,
      scale,
      D,
      Q_TILE_SIZE=ctx.Q_TILE_SIZE,
      K_TILE_SIZE=ctx.K_TILE_SIZE,
      IS_CAUSAL=is_causal
    )


    # S = (Q @ K.transpose(-2, -1)) * scale
    # L = torch.logsumexp(S.to(torch.float32), dim=-1)
    # P = F.softmax(S, dim=-1)
    # O = torch.matmul(P, V)
    
    ctx.save_for_backward(Q, K, V, O, L)
    ctx.is_causal = is_causal
    return O.view(q_shape)
  
  @staticmethod
  def backward(ctx, grad_outputs):
    grad_outputs = rearrange(grad_outputs, "... s d -> (...) s d")
    dQ, dK, dV = flash_bwd(ctx, grad_outputs)
    return dQ, dK, dV, None


class FlashAttentionPyTorchFunc(torch.autograd.Function):
  @staticmethod
  def forward(ctx, Q, K, V, is_causal=False):
    q_shape = Q.shape
    d = Q.shape[-1]
    scale = 1.0 / math.sqrt(d)

    S = (Q @ K.mT) * scale
    if is_causal:
      mask = torch.triu(torch.ones(S.shape[-2], S.shape[-1], device=S.device), diagonal=1).bool()
      S.masked_fill_(mask, -1e6)
    
    L = torch.logsumexp(S.to(torch.float32), dim=-1)
    P = torch.softmax(S, dim=-1)
    O = P @ V
    
    ctx.save_for_backward(Q, K, V, O, L)
    ctx.is_causal = is_causal
    return O

  @staticmethod
  def backward(ctx, grad_outputs):
    dQ, dK, dV = flash_bwd(ctx, grad_outputs)
    return dQ, dK, dV, None
import torch
import math

def learning_rate_scheduler(t, alpha_max, alpha_min, t_w, t_c):
  if t < t_w:
    return t / t_w * alpha_max
  elif t <= t_c:
    return alpha_min + 0.5 * (1 + math.cos((t - t_w) / (t_w - t_c) * math.pi)) * (alpha_max - alpha_min)
  else:
    return alpha_min
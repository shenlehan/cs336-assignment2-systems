import torch
import argparse
from cs336_basics.AdamW import *
from cs336_basics.transformer import *
from cs336_basics.tokenizer import *


def train():
  vocab = torch.load('')
  merges = torch.load('')
  tokenizer = Tokenizer(vocab, merges, special_tokens=['<|endoftext|>'])

  model = TransformerLM()
import torch
from cs336_basics.tokenizer import *
from cs336_basics.bpe import *
from cs336_basics.data_loading import *
import numpy as np

special_tokens = ["<|endoftext|>"]

def train(input_path: str, vocab_size: int):
  vocab, merges = train_bpe(input_path, vocab_size, special_tokens)
  torch.save(vocab, './data/vocab_owt.pkl')
  torch.save(merges, './data/merges_owt.pkl')

def encode(vocab_path, merge_path, input_txt_path, save_name):
  vocab = torch.load(vocab_path)
  merges = torch.load(merge_path)
  tokenizer = Tokenizer(vocab, merges, special_tokens)
  
  with open(input_txt_path, "r", encoding="utf-8", errors='replace') as f:
    raw_text = f.read()

  ids = tokenizer.encode(raw_text)
  ids_array = np.array(ids, dtype=np.uint16)
  output_npy_path = f'./data/{save_name}_ids.npy'
  np.save(output_npy_path, ids_array)

if __name__ == '__main__':
  # train('data/TinyStoriesV2-GPT4-train.txt', 10000)
  # train('/home/shenlehan/cs336/assignment1-basics/data/owt_train.txt', 32000)
  vocab_path = '/home/shenlehan/cs336/assignment1-basics/data/vocab.pkl'
  merge_path = '/home/shenlehan/cs336/assignment1-basics/data/merges.pkl'

  encode(vocab_path, merge_path, \
         '/home/shenlehan/cs336/assignment1-basics/data/TinyStoriesV2-GPT4-train.txt', 'TinyStories-train')
  
  encode(vocab_path, merge_path, \
         '/home/shenlehan/cs336/assignment1-basics/data/TinyStoriesV2-GPT4-valid.txt', 'TinyStories-valid')
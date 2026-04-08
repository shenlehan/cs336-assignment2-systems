import os
import regex as re
from collections import Counter
from multiprocessing import Pool
from cs336_basics.pretokenization_example import *
from collections import defaultdict

PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

# count the frequency
def get_stats(counts):
  pairs = {}
  for word, freq in counts.items():
    for pair in zip(word, word[1:]):
      pairs[pair] = pairs.get(pair, 0) + freq
    
  return pairs

# merge
def merge_vocabs(pair, counts, new_id):
  new_counts = {}
  p1, p2 = pair
  replacement = (p1, p2)
  for word, freq in counts.items():
    if p1 not in word:
      new_counts[word] = new_counts.get(word, 0) + freq
      continue
    
    new_word = []
    i = 0
    while i < len(word):
      if i < len(word) - 1 and word[i] == p1 and word[i + 1] == p2:
        new_word.append(new_id)
        i += 2
      else:
        new_word.append(word[i])
        i += 1

    new_word_tuple = tuple(new_word)
    new_counts[new_word_tuple] = new_counts.get(new_word_tuple, 0) + freq
  
  return new_counts

def process_chunk(input_path, start, end, special_tokens, pattern):
  chunk_counts = Counter()
  special_set = set(special_tokens)
  special_pattern = "(" + "|".join(re.escape(t) for t in special_tokens) + ")"

  with open(input_path, "rb") as f:
    f.seek(start)
    # 读取该分块的字节流并转为字符串 [cite: 213]
    text = f.read(end - start).decode("utf-8", errors="ignore")
  
  # 按照特殊字符切割，确保不跨界合并 [cite: 214, 215]
  parts = re.split(special_pattern, text)
  for part in parts:
    if part in special_set or part == "":
      continue
    # 使用 finditer 节省内存 [cite: 163]
    for match in re.finditer(pattern, part):
      word = match.group()
      byte_tuple = tuple(word.encode("utf-8"))
      chunk_counts[byte_tuple] += 1
  return chunk_counts


def train_bpe(input_path: str, vocab_size: int, special_tokens: list[str], num_processes: int=8):
  split_token = special_tokens[0].encode("utf-8") if special_tokens else b""
  
  with open(input_path, "rb") as f:
    boundaries = find_chunk_boundaries(f, num_processes, split_token)

  tasks = [(input_path, start, end, special_tokens, PAT) 
            for start, end in zip(boundaries[:-1], boundaries[1:])]
  
  with Pool(num_processes) as pool:
    results = pool.starmap(process_chunk, tasks)
  
  counts = Counter()
  for res in results:
    counts.update(res)

  vocab = {i: bytes([i]) for i in range(256)}
  for i, t in enumerate(special_tokens):
    vocab[i + 256] = t.encode("utf-8")

  merges = []
  current_vocab_size = 256 + len(special_tokens)
  
  pairs = Counter()
  pair_to_words = defaultdict(set)

  for word, freq in counts.items():
    for pair in zip(word, word[1:]):
      pairs[pair] += freq
      pair_to_words[pair].add(word)


  while current_vocab_size < vocab_size:
    if not pairs:
      break

    # a useful trick to get max k-v pair's k(and if same v, compare key)
    best_pair = max(
      pairs, 
      key=lambda p: (pairs[p], vocab[p[0]], vocab[p[1]])
    ) 
    
    p1, p2 = best_pair
    merges.append((vocab[p1], vocab[p2]))
    new_token_bytes = vocab[p1] + vocab[p2]
    vocab[current_vocab_size] = new_token_bytes

    affected_words = list(pair_to_words[best_pair])
    for word in affected_words:
      freq = counts[word]
      for old_pair in zip(word, word[1:]):
        pairs[old_pair] -= freq
        if pairs[old_pair] <= 0:
          del pairs[old_pair]
        pair_to_words[old_pair].discard(word)
    
      # 2. 执行合并得到新单词
      new_word = []
      i = 0
      while i < len(word):
        if i < len(word) - 1 and word[i] == p1 and word[i+1] == p2:
          new_word.append(current_vocab_size)
          i += 2
        else:
          new_word.append(word[i])
          i += 1
      new_word = tuple(new_word)

      counts[new_word] = counts.get(new_word, 0) + freq
      for new_pair in zip(new_word, new_word[1:]):
        pairs[new_pair] += freq
        pair_to_words[new_pair].add(new_word)
      
      # 4. 删除旧单词
      del counts[word]

    current_vocab_size += 1
  
  return vocab, merges
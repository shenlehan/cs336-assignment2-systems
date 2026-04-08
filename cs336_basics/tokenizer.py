import torch
import regex as re
from collections import Counter
from cs336_basics.bpe import PAT


class Tokenizer():
  def __init__(self, vocab, merges, special_tokens) -> None:
    self.vocab = vocab # id to byte
    self.merges = { pair: i for i, pair in enumerate(merges) }
    self.byte_to_id = {v: k for k, v in vocab.items()}
    self.special_tokens = special_tokens if special_tokens else []
  
    if self.special_tokens:
      sorted_specials = sorted(self.special_tokens, key=len, reverse=True)
      self.special_pattern = "(" + "|".join(re.escape(t) for t in sorted_specials) + ")"
    else:
      self.special_pattern = None

  @classmethod
  def from_files(cls, vocab_filepath, merges_filepath, special_tokens=None):
    vocab = torch.load(vocab_filepath)
    merges = torch.load(merges_filepath)
    return cls(vocab, merges, special_tokens)

  # merge adjcent characters in each word
  def _merge_word(self, word: tuple[bytes, ...]):
    curr_word = list(word)

    while len(curr_word) > 1:
      best_pair = None
      min_rank = float('inf')

      for i in range(len(curr_word) - 1):
        pair = (curr_word[i], curr_word[i + 1])
        rank = self.merges.get(pair, float('inf'))
        if rank < min_rank:
          min_rank = rank
          best_pair = pair

      if best_pair is None:
        break

      new_word = []
      p1, p2 = best_pair[0], best_pair[1]
      i = 0

      while i < len(curr_word):
        if i < len(curr_word) - 1 and curr_word[i] == p1 and curr_word[i + 1] == p2:
          new_word.append(p1 + p2)
          i += 2
        else:
          new_word.append(curr_word[i])
          i += 1

      curr_word = new_word

    return [self.byte_to_id[b] for b in curr_word]
      

  def encode(self, text):
    if not self.special_pattern:
      parts = [text]
    else:
      parts = re.split(self.special_pattern, text)

    ids = []
    special_set = set(self.special_tokens)

    for part in parts:
      if part in special_set:
        ids.append(self.byte_to_id[part.encode("utf-8")])
      else:
        for match in re.finditer(PAT, part):
          word_bytes = tuple(bytes([b]) for b in match.group().encode("utf-8"))
          ids.extend(self._merge_word(word_bytes))

    return ids

    
  def decode(self, ids: list[int]):
    byte_segments = [self.vocab[i] for i in ids]
    full_bytes = b"".join(byte_segments)
    return full_bytes.decode("utf-8", errors="replace")


  def encode_iterable(self, iterable):
    for text_chunk in iterable:
      for token_id in self.encode(text_chunk):
        yield token_id
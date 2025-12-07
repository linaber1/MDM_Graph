import pickle
import json
from transformers import AutoTokenizer

# Load meta
with open('meta.pkl', 'rb') as f:
    meta = pickle.load(f)

block_size = meta['block_size']
vocab_size = meta['vocab_size']

print(f"block_size: {block_size}")
print(f"vocab_size: {vocab_size}")
print(f"Mask token (vocab_size-1): {vocab_size-1}")

# Load test data
with open('../../data/prosqa_test.json', 'r') as f:
    test_data = json.load(f)

# Initialize tokenizer
tokenizer = AutoTokenizer.from_pretrained('gpt2')
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# Check first sample
sample = test_data[0]
question = sample.get('question', '').strip()
answer = sample.get('answer', '').strip()

print(f"\nQuestion: {question[:100]}...")
print(f"Answer: {answer}")

# Tokenize
question_tokens = tokenizer.encode(question + '\n', add_special_tokens=False)
answer_tokens = tokenizer.encode(answer, add_special_tokens=False)

print(f"\nQuestion length: {len(question_tokens)}")
print(f"Answer length: {len(answer_tokens)}")

# Create tokens as test.py does
tokens = question_tokens
if len(tokens) < block_size:
    tokens = tokens + [vocab_size - 1] * (block_size - len(tokens))
else:
    tokens = tokens[:block_size]

print(f"\nTotal tokens length: {len(tokens)}")
print(f"Number of mask tokens (vocab_size-1): {tokens.count(vocab_size-1)}")
print(f"\nFirst 10 tokens: {tokens[:10]}")
print(f"Last 10 tokens: {tokens[-10:]}")
print(f"Tokens around question end: {tokens[len(question_tokens)-5:len(question_tokens)+10]}")

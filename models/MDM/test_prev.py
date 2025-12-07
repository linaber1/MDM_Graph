# python test.py --config=1_4_320_seed111111 --ckpt_iter=80000


import os
from model import GPTConfig, GPT
import numpy as np
import networkx as nx
import argparse
import pickle
import re
import torch
import json
from transformers import AutoTokenizer


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--ckpt_iter', type=int, default=240000)
    parser.add_argument('--config', type=str, default='1_4_320_seed111111')
    parser.add_argument('--temperature', type=float, default=0.01)
    parser.add_argument('--device', type=str, default='cuda:0')
    return parser.parse_args()

args = parse_args()

ckpt_iter = args.ckpt_iter
device = args.device
temperature = args.temperature
config = args.config



meta_path = f'meta.pkl'

print(f"Loading meta from {meta_path}...")
with open(meta_path, 'rb') as f:
    meta = pickle.load(f)

block_size = meta['block_size']
vocab_size = meta['vocab_size']


out_dir = f'out/{config}/'


ckpt_path = os.path.join(out_dir, f'{ckpt_iter}_ckpt.pt')
checkpoint = torch.load(ckpt_path, map_location=device)
gptconf = GPTConfig(**checkpoint['model_args'])
model = GPT(gptconf)
state_dict = checkpoint['model']
unwanted_prefix = '_orig_mod.'
for k,v in list(state_dict.items()):
    if k.startswith(unwanted_prefix):
        state_dict[k[len(unwanted_prefix):]] = state_dict.pop(k)
model.load_state_dict(state_dict)

model.eval()
model.to(device)


def check_path(a, b):
    if(a == b):
        return ""
    return 'Wrong'


# Load test data from prosqa_test_processed.json
data_path = '../../data/prosqa_test.json'
with open(data_path, 'r') as f:
    test_data = json.load(f)

# Initialize tokenizer
tokenizer = AutoTokenizer.from_pretrained('gpt2')
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

print(f"Loaded {len(test_data)} test samples")




# Process test data into batches
def prepare_test_batch(data, indices):
    global max_answer_len
    batch_x = []
    batch_y = []
    metadata = []  # Store question_len and answer_tokens for each sample
    
    for idx in indices:
        sample = data[idx]
        question = sample.get('question', '').strip()
        answer = sample.get('answer', '').strip()
        
        # Tokenize question and answer separately to know the boundary
        question_tokens = tokenizer.encode(question + '\n', add_special_tokens=False)
        answer_tokens = tokenizer.encode(answer, add_special_tokens=False)
        
        # Combine: question + answer
        tokens = question_tokens # will add masked answer tokens next
        question_len = len(question_tokens)
        answer_len = len(answer_tokens)
        #if answer_len > max_answer_len:
        #    max_answer_len = answer_len

        # Pad or truncate to block_size
        if len(tokens) < block_size:
            tokens = tokens + [vocab_size - 1] * (block_size - len(tokens)) # put the token mask id (vocab_size-1)
        else:
            tokens = tokens[:block_size]
        
        tokens = torch.tensor(tokens, dtype=torch.int64)
        
        # x: question tokens + masked answer tokens
        # y: full sequence with question tokens set to -100
        x = tokens.clone()
        y = tokens.clone()
        y[:question_len] = -100
        
        batch_x.append(x)
        batch_y.append(y)
        metadata.append({'question_len': question_len, 'answer_tokens': answer_tokens})
    
    x_batch = torch.stack(batch_x)
    y_batch = torch.stack(batch_y)
    
    return x_batch.to(device), y_batch.to(device), metadata

a = len(test_data)  # Number of test samples
#bp = block_size // 2  # For compatibility with original code


print(f"Testing on {a} samples with block_size={block_size}")



from tqdm import tqdm

wrong = 0
correct = 0
max_time_step = 20 #block_size #(block_size // 2) + 20  # some buffer

with open(out_dir + f'pred_{ckpt_iter}.txt', 'w') as f:
    pass

print(f"Starting evaluation on {a} test samples...")

for i in tqdm(range(a)):
    # Get the sample data
    sample = test_data[i]
    question = sample.get('question', '').strip()
    answer = sample.get('answer', '').strip()
    
    # Prepare single sample batch (now returns metadata with question_len and answer_tokens)
    x_batch, y_batch, metadata = prepare_test_batch(test_data, [i])
    x = x_batch[0:1, :]  # Keep batch dimension
    y_target = y_batch[0]  # Ground truth for comparison
    
    # Extract metadata for this sample
    question_len = metadata[0]['question_len']
    answer_tokens = metadata[0]['answer_tokens']
    
    # Generate predictions
    y_pred_tensor = model.generate(x, max_time_step, temperature=temperature)
    y_pred = y_pred_tensor[0].tolist()
    
    # Extract the question tokens from prediction (first question_len tokens)
    question_pred = y_pred[:question_len]
    
    # Get the last 5 tokens from prediction (excluding padding tokens if vocab_size-1 is pad)
    # Filter out padding tokens
    pred_without_padding = [tok for tok in y_pred if tok != vocab_size - 1]
    last_5_tokens = pred_without_padding[-5:] if len(pred_without_padding) >= 5 else pred_without_padding
    
    # Check if answer tokens are contained in the last 5 tokens
    # We'll check if answer_tokens is a subsequence of last_5_tokens
    is_correct = False
    if len(answer_tokens) <= len(last_5_tokens):
        # Check all possible positions where answer could start
        for start_idx in range(len(last_5_tokens) - len(answer_tokens) + 1):
            if last_5_tokens[start_idx:start_idx + len(answer_tokens)] == answer_tokens:
                is_correct = True
                break
    
    if is_correct:
        correct += 1
        symbol = ""
    else:
        wrong += 1
        symbol = "Wrong"
    
    # Decode generated text (excluding question part)
    generated_after_question = y_pred[question_len:]
    # Filter out padding tokens from generated part
    generated_no_pad = [tok for tok in generated_after_question if tok != vocab_size - 1]
    
    generated_text = tokenizer.decode(generated_no_pad) if generated_no_pad else "[NO GENERATION]"
    
    # Decode answer tokens for comparison
    answer_text_decoded = tokenizer.decode(answer_tokens)
    
    # Decode last 5 tokens for display
    last_5_decoded = tokenizer.decode(last_5_tokens) if last_5_tokens else "[EMPTY]"
    
    # Write predictions to file
    with open(out_dir + f'pred_{ckpt_iter}.txt', 'a') as f:
        f.write(f"Sample {i}: {symbol}\n")
        f.write(f"  Question: {question}\n")
        f.write(f"  Expected Answer: {answer}\n")
        f.write(f"  Generated Answer: {generated_text}\n")
        f.write(f"  Expected Answer (decoded from tokens): {answer_text_decoded}\n")
        f.write(f"  Last 5 tokens decoded: {last_5_decoded}\n")
        if len(generated_no_pad) > 0:
            f.write(f"  Generated tokens count: {len(generated_no_pad)}\n")
        f.write(f"\n")

# Write summary statistics
with open(out_dir + f'pred_{ckpt_iter}.txt', 'a') as f:
    f.write(f'\n=== Summary ===\n')
    f.write(f'Total samples: {a}\n')
    f.write(f'Correct: {correct}\n')
    f.write(f'Wrong: {wrong}\n')
    f.write(f'Accuracy: {(correct * 100.0) / a:.2f}%\n')
    f.write(f'Error rate: {(wrong * 100.0) / a:.2f}%\n')

print(f"\nEvaluation complete!")
print(f"Accuracy: {(correct * 100.0) / a:.2f}% ({correct}/{a})")
print(f"Results saved to: {out_dir}pred_{ckpt_iter}.txt")
    





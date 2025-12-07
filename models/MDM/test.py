
#/home/v-lberrayana/coconut/models/MDM/out/12_12_768_seed111111/14000_ckpt.pt
# pyhthon test.py --ckpt_iter=14000 --config=12_12_768_seed111111

import os
from model import GPTConfig, GPT
import numpy as np
import networkx as nx
import argparse
import pickle
import re
import torch


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--ckpt_iter', type=int, default=240000)
    parser.add_argument('--config', type=str, default='1_4_320')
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


#test_data = np.memmap('train.bin', dtype=np.uint16, mode='r')

import json
data_path = '../../data/prosqa_test_processed.json'
with open(data_path, 'r') as f:
    test_data = json.load(f)


from transformers import AutoTokenizer
# Initialize tokenizer
tokenizer = AutoTokenizer.from_pretrained('gpt2')
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

print(f"Loaded {len(test_data)} samples for testing")








def get_batch():
    data = test_data
    batch_size = 1

    # Randomly sample batch_size samples from the data
    indices = torch.randint(len(data), (batch_size,))
    
    batch_x = []
    batch_y = []
    
    for idx in indices:
        sample = data[idx.item()]
        question = sample.get('question', '').strip()
        answer = sample.get('answer', '').strip()
        
        # Tokenize question and answer separately to know the boundary
        question_tokens = tokenizer.encode(question + '\n', add_special_tokens=False)
        answer_tokens = tokenizer.encode( answer, add_special_tokens=False)
        
        # Combine: question + answer
        tokens = question_tokens + answer_tokens
        question_len = len(question_tokens)
        answer_len = len(answer_tokens)
        
        # Pad or truncate to block_size
        if len(tokens) < block_size:
            tokens = tokens + [tokenizer.pad_token_id] * (block_size - len(tokens)) 
        else:
            tokens = tokens[:block_size]
        
        tokens = torch.tensor(tokens, dtype=torch.int64)
        
        # x is the full sequence (question + answer)
        # y is the same, but we'll mask out the question part in the loss
        x = tokens.clone()
        y = tokens.clone()
        
        # Set y to -100 for question tokens (so they don't contribute to loss)
        y[:question_len] = -100
        
        # Mask random answer tokens for the model to predict
        if answer_len > 0:
            a = 1  # Single sample
            
            # Apply mask to answer tokens only
            answer_start = question_len
            answer_end = min(question_len + answer_len, block_size)
            x_answer = x[answer_start:answer_end].clone()
            
            # Calculate actual answer length (may be truncated)
            actual_answer_len = len(x_answer)
            
            if actual_answer_len > 0:
                bp = actual_answer_len
                
                probs = torch.ones(bp).cuda() if device_type == 'cuda' else torch.ones(bp)
                probs[0] = 20
                probs = probs / probs.sum()
                k = torch.multinomial(probs, 1).item() + 1
                
                perm = torch.rand(a, bp).argsort(dim=1)
                
                mask = torch.zeros((a, bp), dtype=torch.bool)
                mask.scatter_(1, perm[:, :k], True)
                
                x_answer[mask[0]] = vocab_size - 1
            
            x[answer_start:answer_end] = x_answer
            
            # Update y to set non-masked positions to -100
            masked = (x == vocab_size - 1)
            y = torch.where(masked, y, -100)
        
        batch_x.append(x)
        batch_y.append(y)
    
    x_batch = torch.stack(batch_x)
    y_batch = torch.stack(batch_y)
    
    if True : #device_type == 'cuda':
        # pin arrays x,y, which allows us to move them to GPU asynchronously (non_blocking=True)
        x_batch, y_batch = x_batch.pin_memory().to(device, non_blocking=True), y_batch.pin_memory().to(device, non_blocking=True)
    else:
        x_batch, y_batch = x_batch.to(device), y_batch.to(device)
    return x_batch, y_batch
















#test_data = torch.stack([torch.from_numpy(test_data.astype(np.int64))])
#test_data = test_data.view(len(test_data[0])//block_size, block_size).cuda()

a,b = test_data.shape
bp = b//2








#test_data_start = test_data.clone()


#test_data_start[:,bp:] = vocab_size-1

#print(test_data_start[0])



from tqdm import tqdm
wrong = 0
max_time_step = bp
bias = 0

with open(out_dir + f'pred_{ckpt_iter}.txt', 'w') as f:
    pass

a = a//a


for i in tqdm(range(a)):
    x = test_data_start[i+bias:i+1+bias,:]
    
    y = model.generate(x, max_time_step, temperature=temperature)
    #print(y[0])

    y_pred = y[0].tolist()

    
    #print(y_pred)

    with open(out_dir + f'pred_{ckpt_iter}.txt', 'a') as f:
        symbol = check_path(y_pred,test_data[i+bias,:].tolist())
        if(symbol != ""):
            wrong += 1
        #symbol = ' ' + check_path(path_graph, item)
        f.write(str(y_pred) + " " + str(test_data[i+bias,:].tolist()) + " " + symbol + '\n')

with open(out_dir + f'pred_{ckpt_iter}.txt', 'a') as f:
    f.write(f'Wrong rate: {(wrong+0.0)/a}')
    





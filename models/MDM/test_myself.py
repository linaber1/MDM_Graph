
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





for sample in test_data:
    question = sample['question']
    answer = sample['answer']

    #tokenize question and answer
    question_ids = tokenizer.encode(question, add_special_tokens=False)
    answer_ids = tokenizer.encode(answer, add_special_tokens=False)
    input_ids = question_ids + (vocab_size-1) * (block_size - len(question_ids))  # masking

    answer = model.generate(
        torch.tensor([input_ids], dtype=torch.long).to(device),
        max_new_tokens=50,
        do_sample=True,
        temperature=temperature,
        top_k=0,
        top_p=0.9,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.eos_token_id,
    )[0].tolist()[len(question_ids):]   # only keep the generated part


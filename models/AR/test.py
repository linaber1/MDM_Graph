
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
    parser.add_argument('--ckpt_iter', type=int, default=500000)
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


test_data = np.memmap('test.bin', dtype=np.uint16, mode='r')
test_data = torch.stack([torch.from_numpy(test_data.astype(np.int64))])
test_data = test_data.view(len(test_data[0])//block_size, block_size).cuda()

a,b = test_data.shape
bp = b//2

test_data_start = test_data.clone()


test_data_start = test_data_start[:,:13]

print(test_data_start[0])



from tqdm import tqdm
wrong = 0
max_time_step = bp
bias = 0

with open(out_dir + f'pred_{ckpt_iter}.txt', 'w') as f:
    pass

a = a//1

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
    





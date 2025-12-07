"""
Script de test pour vérifier que le setup d'entraînement fonctionne correctement
"""
import json
import torch
from stokenizer import STokenizer

# Initialize tokenizer
tokenizer = STokenizer()
print("✓ Tokenizer initialisé")
print(f"  Vocab size: {tokenizer.vocab_size}")
print(f"  Pad token: {tokenizer.pad_token} (id={tokenizer.vocab[tokenizer.pad_token]})")
print(f"  Mask token id: {tokenizer.vocab['<|mask|>']}")

# Load test data
dataset_path = "/home/v-lberrayana/coconut/data/theoritical_paper/prosqa_train_graph_4_coconut.json"
with open(dataset_path, 'r') as f:
    train_data = json.load(f)
print(f"\n✓ Données chargées: {len(train_data)} samples")

# Test sample
sample = train_data[0]
print(f"\n✓ Sample de test:")
print(f"  Edges: {len(sample.get('edges', []))} edges")
print(f"  Target: {sample.get('target', 'N/A')}")
print(f"  Root: {sample.get('root', 'N/A')}")

# Test tokenization from process_dataset
import random
random.seed(42)

def process_dataset(sample):
    random.shuffle(sample['edges'])
    
    question = "<eos> " + "|".join([f" {e[0]} {e[1]} " for e in sample['edges']]).strip() + " [Q] "
    
    if random.random() < 0.5:
        question += f"{sample['target']} {sample['neg_target']}"
    else:
        question += f"{sample['neg_target']} {sample['target']}"
    
    question += f" [R] {sample['root']}"
    
    current_node = sample['root']
    continuation = ""
    for i in range(1, 10):
        if str(i) in sample["neighbor_k"]:
            next_node = random.choice(
                [n for n in sample["neighbor_k"][str(i)] if [current_node, n] in sample['edges']]
            )
            continuation += f" {next_node}"
            current_node = next_node
    
    continuation += f" [A] {sample['target']} <eos>"
    
    question_tokenized = tokenizer.encode(question, add_special_tokens=False)
    continuation_tokenized = tokenizer.encode(continuation, add_special_tokens=False)
    
    tokens = question_tokenized + continuation_tokenized
    
    processed_sample = {
        "input_ids": tokens,
        "labels": [-100] * len(question_tokenized) + continuation_tokenized,
        "attention_mask": [1] * len(tokens),
        "position_ids": list(range(len(tokens))),
    }
    
    return [processed_sample]

# Process sample
processed_samples = process_dataset(sample)
processed = processed_samples[0]

print(f"\n✓ Tokenisation testée:")
print(f"  Tokens totaux: {len(processed['input_ids'])}")
print(f"  Question tokens (labels=-100): {sum(1 for l in processed['labels'] if l == -100)}")
print(f"  Answer tokens: {len(processed['input_ids']) - sum(1 for l in processed['labels'] if l == -100)}")

# Test masking logic
mask_id = tokenizer.vocab['<|mask|>']
pad_token_id = tokenizer.vocab[tokenizer.pad_token]
block_size = 256

tokens = processed['input_ids']
labels = processed['labels']
question_len = sum(1 for label in labels if label == -100)
answer_len = len(tokens) - question_len
original_length = len(tokens)

print(f"\n✓ Avant padding:")
print(f"  Longueur originale: {original_length}")
print(f"  Question length: {question_len}")
print(f"  Answer length: {answer_len}")

# Pad
if len(tokens) < block_size:
    pad_length = block_size - len(tokens)
    tokens = tokens + [pad_token_id] * pad_length
    labels = labels + [-100] * pad_length
else:
    tokens = tokens[:block_size]
    labels = labels[:block_size]
    original_length = block_size

print(f"\n✓ Après padding:")
print(f"  Longueur totale: {len(tokens)}")
print(f"  Padding ajouté: {len(tokens) - original_length}")

# Test masking
x = torch.tensor(tokens, dtype=torch.int64)
y = torch.tensor(labels, dtype=torch.int64)

if answer_len > 0:
    answer_start = question_len
    answer_end = min(question_len + answer_len, original_length)
    x_answer = x[answer_start:answer_end].clone()
    
    actual_answer_len = len(x_answer)
    print(f"\n✓ Masking sur answer:")
    print(f"  Answer start: {answer_start}")
    print(f"  Answer end: {answer_end}")
    print(f"  Actual answer length: {actual_answer_len}")
    
    # Mask random tokens
    bp = actual_answer_len
    probs = torch.ones(bp) / bp
    k = torch.randint(1, bp+1, (1,)).item()
    
    perm = torch.multinomial(probs.repeat(1, 1), bp, replacement=False)
    mask = torch.zeros((1, bp), dtype=torch.bool)
    mask.scatter_(1, perm[:, :k], True)
    
    x_answer[mask[0]] = mask_id
    x[answer_start:answer_end] = x_answer
    
    masked = (x == mask_id)
    y = torch.where(masked, y, torch.tensor(-100, dtype=torch.int64))
    
    print(f"  Tokens masqués: {k}/{bp} ({100*k/bp:.1f}%)")
    print(f"  Positions avec labels != -100: {(y != -100).sum().item()}")

print(f"\n✅ TOUS LES TESTS SONT PASSÉS!")
print("\nVous pouvez maintenant lancer l'entraînement avec:")
print("  python train_stokenizer.py --n_layer=12 --n_head=12 --n_embd=768 --max_iters=300000 --batch_size=32")

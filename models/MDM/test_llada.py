import os
import argparse
import torch
import json
from transformers import AutoTokenizer, AutoModelForCausalLM
from tqdm import tqdm

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--temperature', type=float, default=0.01)
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--max_new_tokens', type=int, default=50)
    return parser.parse_args()

args = parse_args()

device = args.device
temperature = args.temperature
max_new_tokens = args.max_new_tokens

# Load LLaDA model and tokenizer
print("Loading LLaDA model from HuggingFace...")
model_name = "GSAI-ML/LLaDA-8B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.float16,
    device_map=device
)
model.eval()

print(f"Model loaded successfully on {device}")

# Load test data
data_path = '../../data/prosqa_test.json'
with open(data_path, 'r') as f:
    test_data = json.load(f)

print(f"Loaded {len(test_data)} test samples")

# Create output directory
out_dir = 'out/llada/'
os.makedirs(out_dir, exist_ok=True)

# Clear previous results
with open(out_dir + 'pred_llada.txt', 'w') as f:
    pass

print(f"Starting evaluation on {len(test_data)} test samples...")

wrong = 0
correct = 0

for i in tqdm(range(min(10, len(test_data)))):  # Test on first 10 samples
    sample = test_data[i]
    question = sample.get('question', '').strip()
    answer = sample.get('answer', '').strip()
    
    # Format prompt for LLaDA (instruction format)
    prompt = f"""Answer the following logic question with a single sentence.

Question: {question}
Answer:"""
    
    # Tokenize input
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    input_len = inputs['input_ids'].shape[1]
    
    # Generate answer
    with torch.no_grad():
        outputs = model.generate(
            inputs['input_ids'],
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            do_sample=True if temperature > 0 else False,
            pad_token_id=tokenizer.eos_token_id
        )
    
    # Decode generated text
    generated_text = tokenizer.decode(outputs[0][input_len:], skip_special_tokens=True)
    generated_text = generated_text.strip()
    
    # Simple accuracy check: does the generated answer contain the expected answer
    is_correct = answer.lower() in generated_text.lower()
    
    if is_correct:
        correct += 1
        symbol = ""
    else:
        wrong += 1
        symbol = "Wrong"
    
    # Write predictions to file
    with open(out_dir + 'pred_llada.txt', 'a') as f:
        f.write(f"Sample {i}: {symbol}\n")
        f.write(f"  Question: {question}\n")
        f.write(f"  Expected Answer: {answer}\n")
        f.write(f"  Generated Answer: {generated_text}\n")
        f.write(f"\n")

# Write summary statistics
total = min(10, len(test_data))
with open(out_dir + 'pred_llada.txt', 'a') as f:
    f.write(f'\n=== Summary ===\n')
    f.write(f'Total samples: {total}\n')
    f.write(f'Correct: {correct}\n')
    f.write(f'Wrong: {wrong}\n')
    f.write(f'Accuracy: {(correct * 100.0) / total:.2f}%\n')
    f.write(f'Error rate: {(wrong * 100.0) / total:.2f}%\n')

print(f"\nEvaluation complete!")
print(f"Accuracy: {(correct * 100.0) / total:.2f}% ({correct}/{total})")
print(f"Results saved to: {out_dir}pred_llada.txt")

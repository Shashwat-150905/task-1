import torch
from transformers import GPT2Tokenizer, GPT2LMHeadModel

def generate_text(prompt, model_path="./gpt2-fine-tuned"):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Load your custom fine-tuned model and tokenizer
    tokenizer = GPT2Tokenizer.from_pretrained(model_path)
    model = GPT2LMHeadModel.from_pretrained(model_path).to(device)
    
    # Tokenize the prompt
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    
    # Generate output
    print(f"Generating text for prompt: '{prompt}'\n")
    outputs = model.generate(
        **inputs,
        max_length=100,           # Maximum length of the generated text
        num_return_sequences=1,   # Number of text variations to generate
        no_repeat_ngram_size=2,   # Prevents repetitive loops
        temperature=0.7,          # Higher = more creative, Lower = more predictable
        top_k=50,                 # Limits vocabulary choices to top K probability tokens
        top_p=0.95,               # Nucleus sampling
        do_sample=True            # Required when using temperature, top_k, top_p
    )
    
    # Decode and print the result
    generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    print(generated_text)

# Example usage:
# generate_text("The future of wireless communication lies in")

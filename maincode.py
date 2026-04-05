import torch
from transformers import (
    GPT2Tokenizer, 
    GPT2LMHeadModel, 
    Trainer, 
    TrainingArguments, 
    DataCollatorForLanguageModeling
)
from datasets import load_dataset

def main():
    # 1. Configuration & Device Setup
    model_name = "gpt2"
    dataset_path = "custom_dataset.txt"  # Replace with your actual dataset file
    output_dir = "./gpt2-fine-tuned"
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Training on device: {device}")

    # 2. Load Tokenizer and Model
    print("Loading model and tokenizer...")
    tokenizer = GPT2Tokenizer.from_pretrained(model_name)
    
    # CRITICAL: GPT-2 lacks a default padding token. 
    # We assign the End-Of-Sequence (EOS) token as the padding token.
    tokenizer.pad_token = tokenizer.eos_token

    model = GPT2LMHeadModel.from_pretrained(model_name).to(device)

    # 3. Load and Tokenize the Dataset
    print(f"Loading dataset from {dataset_path}...")
    try:
        raw_datasets = load_dataset("text", data_files={"train": dataset_path})
    except Exception as e:
        print(f"Error loading dataset: {e}\nPlease ensure {dataset_path} exists.")
        return

    def tokenize_function(examples):
        # Tokenize the text, truncate to a max length, and pad
        return tokenizer(
            examples["text"], 
            truncation=True, 
            padding="max_length", 
            max_length=128 # Adjust this based on your average text length and GPU VRAM
        )

    print("Tokenizing dataset...")
    tokenized_datasets = raw_datasets.map(
        tokenize_function, 
        batched=True, 
        remove_columns=["text"] # Remove the raw text to save memory
    )
    
    train_dataset = tokenized_datasets["train"]

    # 4. Data Collator
    # This prepares the batches and automatically creates the labels for language modeling
    # (shifting the input sequence by one token)
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer, 
        mlm=False # mlm=False because GPT-2 is an autoregressive (causal) model, not masked like BERT
    )

    # 5. Define Training Arguments
    training_args = TrainingArguments(
        output_dir=output_dir,
        overwrite_output_dir=True,
        num_train_epochs=3,              # Adjust based on dataset size
        per_device_train_batch_size=8,   # Reduce if you encounter CUDA Out Of Memory errors
        save_steps=500,
        save_total_limit=2,              # Only keep the last 2 checkpoints to save disk space
        logging_steps=100,
        learning_rate=5e-5,
        weight_decay=0.01,
        fp16=torch.cuda.is_available(),  # Enable mixed precision for faster training on modern GPUs
    )

    # 6. Initialize Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        data_collator=data_collator,
        train_dataset=train_dataset,
    )

    # 7. Start Fine-Tuning
    print("Starting training...")
    trainer.train()

    # 8. Save the Fine-Tuned Model
    print(f"Saving fine-tuned model to {output_dir}")
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    print("Training complete!")

if __name__ == "__main__":
    main()

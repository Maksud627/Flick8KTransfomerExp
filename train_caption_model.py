# train_caption_model.py

import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import VisionEncoderDecoderModel, ViTImageProcessor, AutoTokenizer
from torch.optim import AdamW
from PIL import Image
import os
import argparse
from tqdm import tqdm
import sacrebleu

# --- 1. The Dataset Class ---
# This class prepares your data for PyTorch.
class FlickrDataset(Dataset):
    def __init__(self, df, tokenizer, image_processor):
        self.df = df
        self.tokenizer = tokenizer
        self.image_processor = image_processor
        # Group captions by image path for validation
        self.image_to_captions = self.df.groupby('image_path')['model_caption'].apply(list).to_dict()
        self.image_paths = list(self.image_to_captions.keys())

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image_path = self.image_paths[idx]
        
        # For training, we pick one random caption for the image.
        # This is a common practice to make training more robust.
        caption = self.image_to_captions[image_path][0] # Simplified: just take the first one
        
        # Preprocess the image
        try:
            image = Image.open(image_path).convert("RGB")
            pixel_values = self.image_processor(image, return_tensors="pt").pixel_values
        except FileNotFoundError:
            print(f"Warning: Image not found at {image_path}. Returning empty tensor.")
            pixel_values = torch.zeros((1, 3, 224, 224))

        # Tokenize the caption
        labels = self.tokenizer(caption, padding="max_length", max_length=64, truncation=True, return_tensors="pt").input_ids
        
        return {
            "pixel_values": pixel_values.squeeze(0), # Remove batch dimension
            "labels": labels.squeeze(0), # Remove batch dimension
            "image_path": image_path # For validation
        }

# --- 2. Training and Evaluation Loops ---

def train_one_epoch(model, dataloader, optimizer, device, epoch):
    model.train()
    total_loss = 0
    pbar = tqdm(dataloader, desc=f"Training Epoch {epoch+1}")
    
    for batch in pbar:
        optimizer.zero_grad()
        
        pixel_values = batch["pixel_values"].to(device)
        labels = batch["labels"].to(device)
        
        # Forward pass
        outputs = model(pixel_values=pixel_values, labels=labels)
        loss = outputs.loss
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        pbar.set_postfix({"Loss": loss.item()})
        
    avg_loss = total_loss / len(dataloader)
    print(f"Average Training Loss: {avg_loss:.4f}")
    return avg_loss

@torch.no_grad()
def evaluate(model, dataloader, tokenizer, device, dataset_obj):
    model.eval()
    predictions = []
    references = []
    
    pbar = tqdm(dataloader, desc="Validating")
    for batch in pbar:
        pixel_values = batch["pixel_values"].to(device)
        image_paths = batch["image_path"]
        
        # Generate captions using the model
        generated_ids = model.generate(pixel_values, max_length=64)
        
        # Decode the generated IDs back to text
        generated_captions = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)
        
        # Prepare ground truth captions for BLEU score
        # sacrebleu expects a list of lists of references
        refs_for_batch = []
        for path in image_paths:
            # Get all 5 human captions for each image
            human_captions = dataset_obj.image_to_captions[path]
            # Clean them by removing start/end tokens
            cleaned_refs = [cap.replace("<startseq>", "").replace("<endseq>", "").strip() for cap in human_captions]
            refs_for_batch.append(cleaned_refs)

        predictions.extend(generated_captions)
        references.extend(refs_for_batch)

    # Calculate BLEU score
    bleu = sacrebleu.corpus_bleu(predictions, references)
    
    print(f"Validation BLEU Score: {bleu.score:.2f}")
    return bleu.score

# --- 3. Main Function ---

def main():
    # --- Argument Parser ---
    # This lets us run experiments from the command line
    parser = argparse.ArgumentParser(description="Train and fine-tune an image captioning model.")
    parser.add_argument("--run_name", type=str, required=True, help="A name for this training run (e.g., 'baseline_run').")
    parser.add_argument("--epochs", type=int, default=10, help="Number of training epochs.")
    parser.add_argument("--lr", type=float, default=5e-5, help="Learning rate.")
    parser.add_argument("--weight_decay", type=float, default=0.0, help="Weight decay for regularization.")
    parser.add_argument("--batch_size", type=int, default=8, help="Batch size (use smaller for low RAM).")
    
    args = parser.parse_args()
    
    # --- Setup ---
    device = torch.device("cpu")
    print(f"Using device: {device}")
    
    output_dir = f"run_{args.run_name}"
    os.makedirs(output_dir, exist_ok=True)
    
    # --- Load Model and Tokenizers ---
    print("Loading pre-trained model...")
    model = VisionEncoderDecoderModel.from_encoder_decoder_pretrained("openai/clip-vit-base-patch32", "distilgpt2").to(device)
    image_processor = ViTImageProcessor.from_pretrained("openai/clip-vit-base-patch32")
    tokenizer = AutoTokenizer.from_pretrained("distilgpt2")
    
    # Set special tokens for the decoder
    tokenizer.pad_token = tokenizer.eos_token
    model.config.eos_token_id = tokenizer.eos_token_id
    model.config.decoder_start_token_id = tokenizer.bos_token_id
    model.config.pad_token_id = tokenizer.pad_token_id
    
    # --- Load Data ---
    print("Loading and preparing data...")
    df = pd.read_csv("data/prepared_captions.csv")
    
    # Split data: 80% train, 20% validation
    train_df = df.sample(frac=0.8, random_state=42)
    val_df = df.drop(train_df.index)
    
    train_dataset = FlickrDataset(train_df, tokenizer, image_processor)
    val_dataset = FlickrDataset(val_df, tokenizer, image_processor)
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size)
    
    # --- Optimizer ---
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    
    # --- Training Loop ---
    best_bleu = 0.0
    for epoch in range(args.epochs):
        train_one_epoch(model, train_loader, optimizer, device, epoch)
        bleu_score = evaluate(model, val_loader, tokenizer, device, val_dataset)
        
        if bleu_score > best_bleu:
            best_bleu = bleu_score
            print(f"New best BLEU score: {best_bleu:.2f}. Saving model...")
            model.save_pretrained(os.path.join(output_dir, "best_model"))

    print(f"Training finished. Best validation BLEU score: {best_bleu:.2f}")


if __name__ == "__main__":
    main()
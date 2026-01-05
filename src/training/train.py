import torch
from torch.utils.data import DataLoader
from src.models.multimodal_qwen import MultimodalQwen
# from src.data.dataset import InterviewDataset # Assuming this exists

def train():
    # Hyperparameters
    batch_size = 4
    lr = 1e-4
    epochs = 3
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if torch.backends.mps.is_available():
        device = "mps"

    # Model
    model = MultimodalQwen().to(device)
    
    # Enable gradients for Projector
    for param in model.projector.parameters():
        param.requires_grad = True
        
    # LoRA Setup (Conceptual)
    # from peft import LoraConfig, get_peft_model
    # config = LoraConfig(...)
    # model.qwen = get_peft_model(model.qwen, config)
    
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=lr)
    
    # Dummy Data Loop
    print("Starting training...")
    for epoch in range(epochs):
        # for batch in dataloader:
        #     whisper_feats = batch['whisper'].to(device)
        #     emotion_feats = batch['emotion'].to(device)
        #     input_ids = batch['input_ids'].to(device)
        #     labels = batch['labels'].to(device)
            
        #     outputs = model(input_ids, attention_mask, whisper_feats, emotion_feats)
        #     loss = outputs.loss # Need to ensure model calculates loss
            
        #     loss.backward()
        #     optimizer.step()
        #     optimizer.zero_grad()
        
        print(f"Epoch {epoch+1} completed.")

if __name__ == "__main__":
    train()

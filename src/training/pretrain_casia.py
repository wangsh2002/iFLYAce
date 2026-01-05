import torch
from torch.utils.data import DataLoader
from src.models.multimodal_qwen import MultimodalQwen
from src.data.casia_dataset import CASIADataset, collate_fn
from src.data.preprocess import preprocess_dataset
from transformers import get_linear_schedule_with_warmup
import os

def train_pre_alignment():
    # --- 配置 ---
    casia_root = "/Users/apple/Documents/IFLYAce/data/CASIA" # 请修改为您实际的 CASIA 数据集路径
    output_dir = "./checkpoints/pre_alignment"
    # 优化配置：Mac 上 num_workers=0 通常最快且最稳定
    batch_size = 1 
    gradient_accumulation_steps = 4 
    lr = 1e-3 
    epochs = 5 
    max_steps_per_epoch = None 
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if torch.backends.mps.is_available():
        device = "mps"
    
    os.makedirs(output_dir, exist_ok=True)
    print(f"Using device: {device}")

    # --- 预处理检查与执行 ---
    print("Checking and running preprocessing if needed...")
    preprocess_dataset()

    # --- 数据准备 ---
    print("Initializing Dataset...")
    # cache_in_ram=False 保证不爆内存，num_workers=0 保证加载速度和稳定性
    dataset = CASIADataset(root_dir=casia_root, device='cpu', cache_in_ram=False) 
    
    if len(dataset) == 0:
        print("Error: Dataset is empty. Please check the path and folder structure.")
        return

    # num_workers=0 避免 Mac 多进程开销
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_fn, num_workers=0)

    # --- 模型准备 ---
    print("Initializing Model...")
    model = MultimodalQwen().to(device)
    
    # 冻结 Qwen，只训练 Projector
    for param in model.qwen.parameters():
        param.requires_grad = False
    
    # Enable Gradient Checkpointing to save memory
    model.qwen.gradient_checkpointing_enable()
    
    for param in model.projector.parameters():
        param.requires_grad = True
        
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=lr)
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=100, num_training_steps=len(dataloader)*epochs)

    # --- 训练循环 ---
    model.train()
    print("Starting Pre-alignment Training...")
    
    for epoch in range(epochs):
        total_loss = 0
        for step, batch in enumerate(dataloader):
            if max_steps_per_epoch is not None and step >= max_steps_per_epoch:
                print(f"Reached max steps {max_steps_per_epoch}, stopping epoch.")
                break
            if batch is None: continue
            
            # 目前 batch_size=1，手动处理列表
            for sample in batch:
                whisper_feats = sample['whisper_features'].unsqueeze(0).to(device) # (1, Seq, Dim)
                emotion_feats = sample['emotion_features'].unsqueeze(0).to(device)
                text_label = sample['text_label']
                
                # 构造输入: Audio + Text Label
                # 在训练时，我们需要计算 Causal LM Loss
                # 简单做法：将 text_label 作为 target
                
                # 1. Tokenize text
                text_inputs = model.tokenizer(text_label, return_tensors="pt").to(device)
                input_ids = text_inputs.input_ids
                attention_mask = text_inputs.attention_mask
                
                # 2. Forward
                # 注意：MultimodalQwen 的 forward 需要修改以支持 labels 计算 loss
                # 这里我们假设 forward 返回的是 CausalLMOutputWithPast
                # 我们需要手动拼接 labels
                
                # 为了简单，我们修改 MultimodalQwen 的 forward 或者在这里手动调用内部逻辑
                # 这里演示手动调用逻辑以计算 Loss
                
                whisper_embeds, emotion_embeds = model.projector(whisper_feats, emotion_feats)
                audio_embeds = torch.cat([whisper_embeds, emotion_embeds], dim=1) # (1, Audio_Seq, Dim)
                
                text_embeds = model.qwen.model.embed_tokens(input_ids) # (1, Text_Seq, Dim)
                
                # 拼接: [Audio, Text]
                inputs_embeds = torch.cat([audio_embeds, text_embeds], dim=1)
                
                # 构造 Labels
                # Audio 部分的 label 是 -100 (不计算 loss)，Text 部分是 input_ids
                audio_labels = torch.full((1, audio_embeds.shape[1]), -100, dtype=torch.long, device=device)
                text_labels = input_ids
                labels = torch.cat([audio_labels, text_labels], dim=1)
                
                # Attention Mask
                audio_mask = torch.ones((1, audio_embeds.shape[1]), device=device)
                full_attention_mask = torch.cat([audio_mask, attention_mask], dim=1)
                
                outputs = model.qwen(
                    inputs_embeds=inputs_embeds,
                    attention_mask=full_attention_mask,
                    labels=labels
                )
                
                loss = outputs.loss
                loss = loss / gradient_accumulation_steps
                loss.backward()
                
                total_loss += loss.item() * gradient_accumulation_steps

            if (step + 1) % gradient_accumulation_steps == 0:
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                
            if step % 10 == 0:
                print(f"Epoch {epoch+1}, Step {step}, Loss: {loss.item() * gradient_accumulation_steps:.4f}")

        print(f"Epoch {epoch+1} Average Loss: {total_loss / len(dataloader):.4f}")
        
        # 保存 Checkpoint
        torch.save(model.projector.state_dict(), os.path.join(output_dir, f"projector_epoch_{epoch+1}.bin"))

if __name__ == "__main__":
    train_pre_alignment()

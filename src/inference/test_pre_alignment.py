import torch
from src.models.multimodal_qwen import MultimodalQwen
from src.utils.audio_processing import AudioProcessor
import os

def test_pre_alignment():
    # --- 配置 ---
    # 假设您刚刚训练好的权重保存在这里
    checkpoint_path = "./checkpoints/pre_alignment/projector_epoch_1.bin" 
    
    # 找一个测试音频 (请替换为您实际存在的音频路径)
    # 这里我们尝试找 CASIA 数据集里的一个文件
    test_audio_path = None
    casia_root = "/Users/apple/Documents/IFLYAce/data/CASIA"
    for root, dirs, files in os.walk(casia_root):
        for file in files:
            if file.endswith(".wav"):
                test_audio_path = os.path.join(root, file)
                break
        if test_audio_path: break
    
    if not test_audio_path:
        print("Error: No test audio found in CASIA folder.")
        return

    print(f"Testing with audio: {test_audio_path}")
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if torch.backends.mps.is_available():
        device = "mps"
    print(f"Using device: {device}")

    # --- 加载模型 ---
    print("Loading Model...")
    model = MultimodalQwen().to(device)
    
    # 加载训练好的 Projector 权重
    if os.path.exists(checkpoint_path):
        print(f"Loading projector weights from {checkpoint_path}")
        model.projector.load_state_dict(torch.load(checkpoint_path, map_location=device))
    else:
        print(f"Warning: Checkpoint {checkpoint_path} not found. Using random weights.")

    processor = AudioProcessor(device=device)

    # --- 推理 ---
    print("Processing Audio...")
    whisper_feats, emotion_feats = processor.process(test_audio_path)
    
    # 构造 Prompt
    # 注意：在 Pre-alignment 阶段，我们训练的是让模型输出情感标签
    # 所以我们给它一个类似的 Prompt，看它能不能补全
    prompt = "这段语音的情绪是："
    
    print("Generating...")
    # 使用 generate 方法 (需要确保 generate 方法已正确实现对 soft tokens 的支持)
    # 由于我们在 multimodal_qwen.py 里的 generate 是概念性的，这里我们手动实现一个简单的生成逻辑
    
    model.eval()
    with torch.no_grad():
        whisper_embeds, emotion_embeds = model.projector(whisper_feats, emotion_feats)
        audio_embeds = torch.cat([whisper_embeds, emotion_embeds], dim=1)
        
        text_inputs = model.tokenizer(prompt, return_tensors="pt").to(device)
        text_embeds = model.qwen.model.embed_tokens(text_inputs.input_ids)
        
        inputs_embeds = torch.cat([audio_embeds, text_embeds], dim=1)
        
        # 简单的贪婪解码生成几个 token
        generated_ids = []
        curr_inputs_embeds = inputs_embeds
        
        for _ in range(10): # 生成 10 个 token
            outputs = model.qwen(inputs_embeds=curr_inputs_embeds)
            next_token_logits = outputs.logits[:, -1, :]
            next_token = torch.argmax(next_token_logits, dim=-1).unsqueeze(0)
            generated_ids.append(next_token.item())
            
            # 准备下一步输入
            next_token_embeds = model.qwen.model.embed_tokens(next_token)
            curr_inputs_embeds = torch.cat([curr_inputs_embeds, next_token_embeds], dim=1)
            
            if next_token.item() == model.tokenizer.eos_token_id:
                break
                
        output_text = model.tokenizer.decode(generated_ids, skip_special_tokens=True)
        print("-" * 30)
        print(f"Prompt: {prompt}")
        print(f"Model Output: {output_text}")
        print("-" * 30)

if __name__ == "__main__":
    test_pre_alignment()

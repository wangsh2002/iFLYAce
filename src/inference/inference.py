import torch
from src.models.multimodal_qwen import MultimodalQwen
from src.utils.audio_processing import AudioProcessor

def main():
    # Configuration
    audio_path = "path/to/interview_audio.wav"
    model_path = "Qwen/Qwen1.5-0.5B" # Or local path
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if torch.backends.mps.is_available():
        device = "mps" # For Mac optimization as mentioned in description

    print(f"Using device: {device}")

    # Initialize components
    processor = AudioProcessor(device=device)
    model = MultimodalQwen(qwen_model_name=model_path).to(device)
    
    # Load weights (simulated)
    # model.load_state_dict(torch.load("path/to/checkpoint.pth"))
    
    # 1. Process Audio
    print("Processing audio...")
    whisper_feats, emotion_feats = processor.process(audio_path)
    
    # 2. Construct Prompt
    prompt = "请根据面试者的语音和情感特征，生成一份包含真实性验证和潜力值预测的评估报告。"
    
    # 3. Generate Report
    print("Generating report...")
    # Note: The generate method in MultimodalQwen is conceptual. 
    # In a real scenario, we'd need to handle the generation loop carefully with soft tokens.
    report = model.generate(whisper_feats, emotion_feats, prompt)
    
    print("-" * 50)
    print("Assessment Report:")
    print(report)
    print("-" * 50)

if __name__ == "__main__":
    main()

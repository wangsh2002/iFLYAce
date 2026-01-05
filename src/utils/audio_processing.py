import torch
import librosa
import numpy as np
import whisper
from transformers import Wav2Vec2ForSequenceClassification, Wav2Vec2FeatureExtractor

class AudioProcessor:
    def __init__(self, device='cpu', cache_dir="./models_cache"):
        self.device = device
        import os
        os.makedirs(cache_dir, exist_ok=True)
        
        # Initialize models
        print(f"Loading Whisper model (cache: {cache_dir})...")
        self.whisper_model = whisper.load_model("base", device=device, download_root=os.path.join(cache_dir, "whisper"))
        
        print(f"Loading Emotion model (cache: {cache_dir})...")
        # Use FeatureExtractor instead of Processor for ER models which might lack tokenizer files
        self.emotion_processor = Wav2Vec2FeatureExtractor.from_pretrained("superb/wav2vec2-base-superb-er", cache_dir=cache_dir)
        self.emotion_model = Wav2Vec2ForSequenceClassification.from_pretrained("superb/wav2vec2-base-superb-er", cache_dir=cache_dir).to(device)

    def load_audio(self, audio_path, sr=16000):
        y, _ = librosa.load(audio_path, sr=sr)
        return y

    def extract_whisper_features(self, audio_array):
        # 1. Pad or trim to 30 seconds (Whisper standard)
        audio_array = whisper.pad_or_trim(audio_array)
        
        # 2. Make log-Mel spectrogram and move to the same device as the model
        mel = whisper.log_mel_spectrogram(audio_array).to(self.device)
        
        # 3. Extract encoder outputs (the high-level audio features)
        with torch.no_grad():
            # encoder returns: (Batch, Seq, Dim) -> e.g. (1, 1500, 512) for base
            features = self.whisper_model.encoder(mel.unsqueeze(0))
            
        return features

    def extract_emotion_features(self, audio_array):
        # 1. Process audio for Wav2Vec2
        # Ensure input is a tensor or numpy array suitable for the processor
        inputs = self.emotion_processor(audio_array, sampling_rate=16000, return_tensors="pt", padding=True)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        # 2. Extract hidden states
        with torch.no_grad():
            outputs = self.emotion_model(**inputs, output_hidden_states=True)
        
        # 3. Use the last hidden state as the feature representation
        # Shape: (Batch, Seq, Dim) -> e.g. (1, Seq, 768)
        features = outputs.hidden_states[-1]
        
        return features

    def process(self, audio_path):
        audio = self.load_audio(audio_path)
        whisper_feats = self.extract_whisper_features(audio)
        emotion_feats = self.extract_emotion_features(audio)
        return whisper_feats, emotion_feats

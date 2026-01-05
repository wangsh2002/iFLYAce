import torch
import torch.nn as nn

class MLPProjector(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim=None):
        super().__init__()
        if hidden_dim is None:
            hidden_dim = output_dim
            
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, output_dim),
            nn.LayerNorm(output_dim)
        )

    def forward(self, x):
        return self.net(x)

class AudioFeatureProjector(nn.Module):
    def __init__(self, whisper_dim, emotion_dim, llm_embedding_dim):
        super().__init__()
        # Projector for Whisper features
        self.whisper_projector = MLPProjector(whisper_dim, llm_embedding_dim)
        # Projector for Emotion features (Wav2Vec2-ER)
        self.emotion_projector = MLPProjector(emotion_dim, llm_embedding_dim)
        
    def forward(self, whisper_features, emotion_features):
        # Map both features to LLM embedding space
        whisper_embeds = self.whisper_projector(whisper_features)
        emotion_embeds = self.emotion_projector(emotion_features)
        
        # Concatenate or fuse them as needed. 
        # Here we return them separately to be handled by the main model, 
        # or they could be concatenated along the sequence dimension.
        return whisper_embeds, emotion_embeds

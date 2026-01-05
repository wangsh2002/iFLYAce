import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer
from .projector import AudioFeatureProjector

class MultimodalQwen(nn.Module):
    def __init__(self, qwen_model_name="Qwen/Qwen1.5-0.5B", whisper_dim=512, emotion_dim=768, cache_dir="./models_cache"):
        super().__init__()
        self.qwen = AutoModelForCausalLM.from_pretrained(qwen_model_name, trust_remote_code=True, cache_dir=cache_dir)
        self.tokenizer = AutoTokenizer.from_pretrained(qwen_model_name, trust_remote_code=True, cache_dir=cache_dir)
        
        # Freeze Qwen parameters initially (or use LoRA later)
        for param in self.qwen.parameters():
            param.requires_grad = False
            
        self.embedding_dim = self.qwen.model.embed_tokens.embedding_dim
        
        self.projector = AudioFeatureProjector(
            whisper_dim=whisper_dim,
            emotion_dim=emotion_dim,
            llm_embedding_dim=self.embedding_dim
        )

    def forward(self, input_ids, attention_mask, whisper_features, emotion_features):
        # 1. Project audio features to embedding space (Soft Tokens)
        whisper_embeds, emotion_embeds = self.projector(whisper_features, emotion_features)
        
        # Combine audio embeddings (e.g., concatenate)
        # Shape: (Batch, Seq_Audio, Dim)
        audio_embeds = torch.cat([whisper_embeds, emotion_embeds], dim=1)
        
        # 2. Get text embeddings
        # Shape: (Batch, Seq_Text, Dim)
        text_embeds = self.qwen.model.embed_tokens(input_ids)
        
        # 3. Concatenate Audio Soft Tokens + Text Tokens
        # This is a simplified view; usually you insert audio tokens at a specific placeholder
        inputs_embeds = torch.cat([audio_embeds, text_embeds], dim=1)
        
        # Adjust attention mask for the new sequence length
        audio_mask = torch.ones(audio_embeds.shape[:2], device=audio_embeds.device)
        combined_attention_mask = torch.cat([audio_mask, attention_mask], dim=1)
        
        # 4. Forward pass through LLM
        outputs = self.qwen(
            inputs_embeds=inputs_embeds,
            attention_mask=combined_attention_mask
        )
        
        return outputs

    def generate(self, whisper_features, emotion_features, prompt_text, max_new_tokens=100):
        # Inference logic
        whisper_embeds, emotion_embeds = self.projector(whisper_features, emotion_features)
        audio_embeds = torch.cat([whisper_embeds, emotion_embeds], dim=1)
        
        input_ids = self.tokenizer(prompt_text, return_tensors="pt").input_ids.to(audio_embeds.device)
        text_embeds = self.qwen.model.embed_tokens(input_ids)
        
        inputs_embeds = torch.cat([audio_embeds, text_embeds], dim=1)
        
        # Use Qwen's generate with inputs_embeds
        # Note: standard generate might not support inputs_embeds directly without modification or using specific hooks
        # This is a conceptual implementation
        outputs = self.qwen.generate(
            inputs_embeds=inputs_embeds,
            max_new_tokens=max_new_tokens
        )
        
        return self.tokenizer.decode(outputs[0], skip_special_tokens=True)

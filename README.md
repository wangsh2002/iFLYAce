# iFLYAce - 多模态智能面试评估系统

## 项目简介
iFLYAce 是一个多模态智能面试评估系统，旨在解决传统面试系统因非语言信息丢失导致评估不准的问题，并解决多模态大模型推理资源消耗大的痛点。

## 核心贡献
1. **Feature Projection 融合方案**: 设计基于 Feature Projection 的融合方案，通过可训练的 MLP Projector 将在 Mac 上可运行的听觉（Whisper）、情感感知（Wav2Vec2-ER）向量映射至 Qwen 0.5b 的词嵌入空间，实现多模态特征的端到端理解。
2. **Pre-alignment + Instruction Tuning**: 设计 Pre-alignment + Instruction Tuning 流程。基于 Qwen API 构造图文对数据进行特征预热，结合 LoRA 进行端到端指令微调，有效缓解异构模态对齐难的问题。
3. **多维评估报告**: 利用对齐后的视听特征，模型联合分析语言内容与非语言行为，输出包含真实性验证、潜力值预测的多维评估报告。
4. **高效推理链路**: 重构推理链路，连续型软向量 (Soft Tokens) 替代离散 Token 输入，并结合统计特征压缩技术，大幅提升吞吐量。

## 成果
- 相比传统 Video-LLM，Token 消耗降低 90%。
- 推理首字延迟 (TTFT) 控制在 500ms 以内。
- 在内部测试集中，对“面试作伪行为”的识别准确率达 88.0%。

## 环境依赖
- Python 3.8+
- PyTorch
- Transformers
- PEFT (LoRA)
- Librosa
- OpenAI Whisper
- Qwen-0.5b

## 目录结构
```
src/
├── models/          # 模型定义 (Projector, Multimodal Qwen)
├── data/            # 数据处理
├── training/        # 训练脚本
├── inference/       # 推理脚本
└── utils/           # 工具函数 (音频特征提取等)
```

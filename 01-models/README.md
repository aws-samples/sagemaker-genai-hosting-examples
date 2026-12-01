# Model deployment examples

This directory contains examples of various model deployments on Amazon SageMaker AI endpoints.

Please note that some model examples are maintained at the repository root level to maintain external links. In future, all model hosting examples will be consolidated into this directory.

The format is:
```
model-provider -> model name -> code examples
```

## List of models

### 2026
- [Decision 3.0 d3-mini (multimodal)](./vllm-sr/d3-mini/)
- [Vela 2.0 0.3B on CPU](./vllm-sr/Vela-2.0-0.3B-cpu/)
- [Decision 2.0 Kai 0.6B on CPU](./vllm-sr/Decision-2.0-Kai-0.6B-cpu/)
- [Decision 2.0 Sol 2B](./vllm-sr/Decision-2.0-Sol-2B/)
- [Strands Decider 2B](./StrandsAgents/strands-decider-2B/)
- [Kimi-K2.7-Code](./Kimi/Kimi-K2.7-Code/)
- [Reflection Beam 1.0 501B-A23B](./ReflectionAI/Beam-1.0-501B-A23B/) - BF16, FP8, and NVFP4 variants; NVFP4 on ml.g7e.24xlarge with a custom vLLM container
- [GLM-5.3-Flash](./GLM/GLM-5.3-Flash/) - FP8 on ml.p5en.48xlarge with a custom vLLM container; NVFP4 on ml.g7e.24xlarge with the AWS vLLM DLC
- [NVIDIA Nemotron-3-Super-120B-A12B (FP8 inference component, NVFP4)](./NVIDIA/Nemotron-3-Super-120B-A12B/)

### 2025
- [GLM-4.5](./Z.ai/GLM-4.5/)
- [gpt-oss](./openai/gpt-oss/)
- [Qwen](../Qwen/)
- [DeepSeek](../Deepseek/)
- [Gemma3](../Gemma3/)
- [Llama4](../Llama4/)
- [Llama3.3](../Llama3.3/)
- [Swiss AI Initiative Apertus](./Swiss-AI/Apertus/)

### 2024 and before
- [Mistral](../Mistral/)
- [Mixtral](../Mixtral/)
- [Falcon](./TII/Falcon-40B/)
- [Zephyr-7B](./HuggingFaceH4/zephyr-7b/)
- [Flan-T5](./google/flan-t5/)

# End-to-End Distributed LLM Engineering Platform

## 1. Project Overview

This project implements an end-to-end distributed LLM fine-tuning and evaluation pipeline using PyTorch, Hugging Face Transformers, PEFT, LoRA, and Distributed Data Parallel (DDP).

The objective is to fine-tune a pretrained Qwen model on a customer-support dataset using supervised fine-tuning (SFT), distributed GPU training, and parameter-efficient fine-tuning.

## 2. Base Model

- Model: Qwen2.5-3B-Instruct
- Architecture: Causal Language Model
- Fine-tuning Method: Supervised Fine-Tuning (SFT)
- Parameter-Efficient Fine-Tuning: LoRA
- Training Precision: FP16

## 3. Dataset

- Dataset: Bitext Customer Support LLM Chatbot Training Dataset
- Source: Hugging Face
- Total Examples: 26,872
- Task: Customer Support Response Generation
- Data Format: Instruction and Response

### Dataset Processing

1. Dataset Download
2. Data Inspection
3. Data Quality Validation
4. Data Cleaning
5. Chat Template Formatting
6. Tokenization
7. Processed Dataset Storage

### Dataset Split

The training pipeline creates the following splits:

- Training: 80%
- Validation: 10%
- Testing: 10%

Random splitting uses a fixed seed for reproducibility.

## 4. Training Infrastructure

- Development Environment: Local Ubuntu
- Training Platform: Google Colab
- Accelerator: 2× NVIDIA Tesla T4
- Framework: PyTorch
- Model Framework: Hugging Face Transformers
- Fine-Tuning Framework: PEFT
- Distributed Strategy: Distributed Data Parallel (DDP)
- Distributed Backend: NVIDIA NCCL
- Distributed Launcher: torchrun
- Training Precision: FP16
- Gradient Checkpointing: Enabled

Each GPU maintains its own model replica under DDP. GPU memory is not pooled between devices.

## 5. LoRA Configuration

- LoRA Rank: 16
- LoRA Alpha: 32
- LoRA Dropout: 0.05
- Bias: None

### Target Modules

Attention layers:
- q_proj
- k_proj
- v_proj
- o_proj

MLP layers:
- gate_proj
- up_proj
- down_proj

## 6. Project Workflow

1. Dataset Download
2. Data Inspection
3. Data Quality Validation
4. Data Cleaning
5. Chat Template Formatting
6. Tokenization
7. Dataset Splitting
8. Tokenizer Loading
9. Base Model Loading
10. LoRA Configuration
11. Distributed Training
12. Model Checkpoint Saving
13. Validation Evaluation
14. Test Evaluation
15. Model Inference
16. Inference Output Validation
17. Final Model and Metrics Saving

## 7. Evaluation

The pipeline records:

- Training Loss
- Evaluation Loss
- Test Loss
- Training Runtime
- Training Throughput Metrics
- Generated Inference Responses
- Basic Inference Output Validation

The current inference validation checks whether prompts and generated responses are non-empty. It does not establish semantic correctness or factual accuracy.

## 8. Expected Outputs

The pipeline generates:

- Fine-tuned LoRA adapter
- Model configuration
- Tokenizer files
- Training checkpoints
- Training metrics
- Evaluation metrics
- Test metrics
- Inference results
- Inference validation results

Expected output directory:

```text
outputs/
├── checkpoints/
├── final_model/
├── all_metrics.json
├── train_results.json
├── eval_results.json
├── test_results.json
├── inference_results.json
└── test_validation.json
```

## 9. Execution

Activate the project environment:

```bash
source .venv/bin/activate
```

Launch distributed training and the complete pipeline using:

```bash
torchrun --standalone --nnodes=1 --nproc_per_node=2 -m pipeline.complete_pipeline
```

The command launches two distributed training processes on the available GPUs.

Training should only be started after verifying the runtime dependencies, GPU availability, and distributed configuration.

## 10. Project Goal

Build a reproducible distributed LLM engineering platform that demonstrates:

- Dataset engineering
- Supervised fine-tuning
- LoRA-based parameter-efficient training
- Multi-GPU distributed training
- Model evaluation
- Inference testing
- Training metrics and artifact management

The project is designed as a foundation for further work in LLM inference engineering, GPU performance optimization, and distributed AI systems.

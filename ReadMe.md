LoRA Fine-Tuned Large Language Model (Instruction Tuning)
 Overview

This project demonstrates how to fine-tune a large language model on consumer hardware using LoRA (Low-Rank Adaptation).
Instead of updating all model parameters, the project trains lightweight LoRA adapters, making LLM fine-tuning feasible on a 6GB GPU.

The goal is to show practical LLM training skills, including handling memory constraints, training stability, and resumable training.

 Objectives

Fine-tune a 7B parameter LLM on custom instruction data
Train efficiently on RTX 2060 (6GB VRAM)
Implement resumable training with checkpoints
Separate base model and adapter weights for reuse

Key Concepts Used
LoRA (Low-Rank Adaptation)
4-bit quantization
FP16 mixed precision
Instruction tuning
Checkpoint-based resume training

Project Structure
llm-lora-finetune/
│
├── data/
│   └── train.jsonl          
│
├── app/
│   ├── train.py             
├── adapters/
│   └── lora/                
│
├── requirements.txt
└── README.md
🗂 Dataset Format

The training dataset is stored in JSONL format, where each line contains one instruction-response pair:

{
  "instruction": "What is LoRA?",
  "response": "LoRA fine-tunes large language models by training low-rank adapter matrices instead of full model weights."
}

Only high-quality, short responses are used to keep training efficient.

Training Details
Base Model: Mistral-7B-Instruct
Fine-tuning Method: LoRA
Trainable Parameters: Only LoRA adapters
Sequence Length: 128 tokens
Batch Size: 1 (with gradient accumulation)
Epochs: 1
Precision: FP16
Quantization: 4-bit
Training automatically resumes from the last checkpoint if interrupted.
How to Train
Activate your environment and run:
python app/train.py
If training stops for any reason, rerunning the same command will resume automatically.
How to Run Inference
After training completes:
python app/infer.py
This loads:
the frozen base model
the trained LoRA adapter
Inference runs in seconds without retraining.
Why LoRA?
Full fine-tuning is too expensive on consumer GPUs
LoRA reduces memory usage by orders of magnitude
Adapter weights are small, portable, and reusable
This is how most industry fine-tuning is done
Hardware Used
GPU: NVIDIA RTX 2060 (6GB VRAM)
RAM: 32 GB
CPU: Ryzen 5

What This Project Demonstrates
Real LLM training (not just prompting)
Working within hardware limits
Understanding of modern fine-tuning techniques
Practical ML engineering skills

License
This project is for educational and portfolio purposes.
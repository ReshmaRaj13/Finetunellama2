Project Workflow – LLaMA-2 Fine-Tuning with QLoRA

This project implements a parameter-efficient fine-tuning workflow for a LLaMA-2 causal language model using QLoRA and the TRL SFTTrainer.

Workflow

Load a pre-trained LLaMA-2 model in 4-bit precision using bitsandbytes.

Inject LoRA adapters into selected transformer layers using PEFT.

Convert instruction–response samples into a single serialized LLaMA chat format.

Tokenize and (optionally) pack sequences for efficient training.

Perform supervised fine-tuning using TRL’s SFTTrainer, updating only the LoRA parameters.

Save the trained adapter weights and training checkpoints for downstream inference or merging with the base model.

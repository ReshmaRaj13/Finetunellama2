# LLaMA-2 Fine-Tuning Workflow (QLoRA + TRl)

This project demonstrates a lightweight and memory-efficient workflow for fine-tuning a LLaMA-2 causal language model using QLoRA and the TRL `SFTTrainer`.

## Project Workflow

1. Load the pre-trained LLaMA-2 model using 4-bit quantization through *bitsandbytes*.
2. Attach Low-Rank Adaptation (LoRA) layers using the PEFT library.
3. Prepare the instruction dataset by converting each sample into a single LLaMA-style prompt–response sequence.
4. Tokenize the formatted text using the original LLaMA-2 tokenizer.
5. Train the model using supervised fine-tuning with TRL’s `SFTTrainer`, updating only the LoRA adapter parameters.
6. Save the trained LoRA adapters and training checkpoints for later inference or merging with the base model.


import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from trl import SFTConfig, SFTTrainer
from swanlab.integration.huggingface import SwanLabCallback
from utils import get_gsm8k_dataset


def train(args):
    # =========================
    # 1. Hopper / H800 基础加速
    # =========================
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    # =========================
    # 2. Training Arguments
    # =========================
    training_args = SFTConfig(
        output_dir=args.checkpoint_dir,
        learning_rate=args.learning_rate,
        adam_beta1=args.adam_beta1,
        adam_beta2=args.adam_beta2,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        lr_scheduler_type=args.lr_scheduler_type,
        logging_steps=args.logging_steps,
        bf16=args.bf16,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        max_seq_length=args.max_seq_length,
        num_train_epochs=args.epochs,
        save_steps=args.save_steps,
        save_strategy=args.save_strategy,
        max_grad_norm=args.max_grad_norm,
        log_on_each_node=False,
        report_to="none",
        optim="adamw_torch_fused",  # ⚡ PyTorch 融合优化器
    )

    # =========================
    # 3. Load Model（不使用 flash-attn）
    # =========================
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name_or_path,
        torch_dtype=torch.bfloat16 if args.bf16 else None,
        cache_dir=args.cache_dir,
    )

    # 🔥 显存换吞吐（强烈推荐）
    model.gradient_checkpointing_enable()

    # 🔥 PyTorch 2.x 编译优化
    #model = torch.compile(model)

    # SFT 单卡：明确放到 cuda，避免 device_map="auto" 的额外开销
    model.to("cuda")

    # =========================
    # 4. Tokenizer
    # =========================
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name_or_path,
        cache_dir=args.cache_dir,
        use_fast=False,   # Qwen 官方推荐
    )
    tokenizer.pad_token = tokenizer.eos_token

    # =========================
    # 5. Logging（可选）
    # =========================
    swanlab_callback = SwanLabCallback(
        project="huggingface",
        experiment_name="qwen2.5-sft"
    )

    # =========================
    # 6. Trainer
    # =========================
    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        args=training_args,
        train_dataset=get_gsm8k_dataset(
            sft=True,
            cache_dir=args.cache_dir,
            first_half=args.split_half == "first_half",
            second_half=args.split_half == "second_half"
        ),
        callbacks=[swanlab_callback],
    )

    # =========================
    # 7. Train
    # =========================
    trainer.train()
    trainer.model.save_pretrained(args.checkpoint_dir)
    trainer.tokenizer.save_pretrained(args.checkpoint_dir)

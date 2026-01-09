import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from trl import GRPOConfig, GRPOTrainer
from swanlab.integration.huggingface import SwanLabCallback
from utils import get_gsm8k_dataset
from reward import REWARD_FUNCS


def train(args):
    # =========================
    # 1. Hopper / H800 基础加速
    # =========================
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    # =========================
    # 2. Training Arguments
    # =========================
    training_args = GRPOConfig(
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
        num_generations=args.num_generations,
        max_prompt_length=args.max_prompt_length,
        max_completion_length=args.max_completion_length,
        num_train_epochs=args.epochs,
        save_steps=args.save_steps,
        save_strategy=args.save_strategy,
        max_grad_norm=args.max_grad_norm,
        log_on_each_node=False,
        use_vllm=args.use_vllm,
        vllm_device=args.vllm_device,
        vllm_gpu_memory_utilization=args.vllm_gpu_ratio,
        report_to="none",
        optim="adamw_torch_fused",  # ⚡ 融合优化器
    )

    # =========================
    # 2.1 vLLM 特殊参数
    # =========================
    if args.use_vllm:
        # GRPOConfig 支持传入 engine_kwargs
        training_args.vllm_engine_kwargs = {
            "max_seq_len": getattr(args, "vllm_max_seq_len", 2048),  # 默认为2048，可在 args 中传
            "enforce_eager": getattr(args, "vllm_enforce_eager", True)
        }

    # =========================
    # 3. Load Model（vLLM 兼容）
    # =========================
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name_or_path,
        torch_dtype=torch.bfloat16 if args.bf16 else None,
        cache_dir=args.cache_dir,
    )

    # 🔥 显存优化（GRPO 非常重要）
    model.gradient_checkpointing_enable()

    # 🔥 PyTorch 2.x 编译（可选）
    # model = torch.compile(model)

    # ❗ 不显式 .to("cuda")，交给 vLLM / Trainer 管理

    # =========================
    # 4. Tokenizer
    # =========================
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name_or_path,
        cache_dir=args.cache_dir,
        use_fast=False,
    )
    tokenizer.pad_token = tokenizer.eos_token

    # =========================
    # 5. Reward Functions
    # =========================
    reward_funcs = [
        REWARD_FUNCS[name.strip()]
        for name in args.reward_funcs.split(',')
    ]

    # =========================
    # 6. Logging（可选）
    # =========================
    swanlab_callback = SwanLabCallback(
        project="huggingface",
        experiment_name="qwen2.5-grpo"
    )

    # =========================
    # 7. Trainer
    # =========================
    trainer = GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        reward_funcs=reward_funcs,
        args=training_args,
        train_dataset=get_gsm8k_dataset(
            cache_dir=args.cache_dir,
            first_half=args.split_half == "first_half",
            second_half=args.split_half == "second_half"
        ),
        callbacks=[swanlab_callback],
    )

    # =========================
    # 8. Train
    # =========================
    trainer.train()
    trainer.model.save_pretrained(args.checkpoint_dir)
    trainer.tokenizer.save_pretrained(args.checkpoint_dir)

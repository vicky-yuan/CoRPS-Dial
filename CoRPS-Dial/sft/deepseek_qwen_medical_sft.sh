#!/bin/bash

set -x

#MODEL_PATH=cache/DeepSeek-R1-Distill-Qwen-14B
MODEL_PATH=cache/DeepSeek-R1-Distill-Qwen-14B-bnb-4bit
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

FORCE_TORCHRUN=1 llamafactory-cli train \
    --model_name_or_path ${MODEL_PATH} \
    --trust_remote_code \
    --stage sft \
    --do_train \
    --do_eval \
    --finetuning_type lora \
    --lora_rank 8 \
    --lora_target q_proj,v_proj \
    --dataset dialog_train \
    --template deepseek3 \
    --cutoff_len 2048 \
    --gradient_checkpointing true \
    --preprocessing_num_workers 2 \
    --dataloader_num_workers 1 \
    --max_samples 1000 \
    --overwrite_cache \
    --output_dir saves/DeepSeek-R1-Distill-Qwen-14B/sft-2e-4 \
    --logging_steps 10 \
    --save_steps 1000 \
    --plot_loss \
    --overwrite_output_dir \
    --save_only_model false \
    --report_to none \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 1 \
    --learning_rate 2e-4 \
    --num_train_epochs 8.0 \
    --lr_scheduler_type cosine \
    --warmup_ratio 0.1 \
    --bf16 \
    --ddp_timeout 180000000 \
    --eval_dataset dialog_eval \
    --per_device_eval_batch_size 1 \
    --eval_strategy steps \
    --eval_steps 1000 \
    --load_best_model_at_end True \
    --metric_for_best_model loss

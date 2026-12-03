"""Hyperparameters and seeding for the ratio extractors."""
import random

import numpy as np
import torch


def set_seed(seed=None):
    if seed is None:
        seed = random.randint(0, 99_999)

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True
    if hasattr(torch, 'set_float32_matmul_precision'):
        torch.set_float32_matmul_precision('medium')

    print(f"Random seed: {seed}")
    return seed


class Config:

    pretrained_model = "law-ai/InLegalBERT"
    hidden_size = 768
    num_attention_heads = 8
    num_integration_heads = 4
    integration_kernel_size = 64
    dropout = 0.1
    integration_layers = 2
    integration_dropout = 0.1

    max_paragraphs = 64
    para_max_length = 160
    min_paragraphs = 6
    trunc_token_budget = 512

    min_headnote_chars = 200
    silver_top_k = 3
    embed_max_length = 256
    embed_batch_size = 64

    batch_size = 28
    gradient_accumulation_steps = 1
    learning_rate = 2e-5
    integration_lr = 5e-4
    num_epochs = 15
    warmup_ratio = 0.1
    weight_decay = 0.01
    max_grad_norm = 1.0
    use_pos_weight = True
    max_pos_weight = 20.0
    use_fp16 = True
    early_stopping_patience = 3

    extract_top_k = 3
    faithfulness_docs = 500
    faithfulness_models = ("integral", "self_attention", "truncation", "meanpool")
    delhi_sample_docs = 2000
    demo_extractions = 25

    train_split = 0.8
    val_split = 0.1
    test_split = 0.1

    save_dir = "./checkpoints"
    log_dir = "./logs"
    dataset_path = "data/Supreme_Court_of_India"
    delhi_path = "data/Delhi_High_Court"
    judge_checkpoint = "checkpoints/outcome_judge.pt"
    judge_max_chunks = 24
    judge_max_length = 512
    judge_num_classes = 2

    device = "cuda" if torch.cuda.is_available() else "cpu"

    resume_checkpoint = False

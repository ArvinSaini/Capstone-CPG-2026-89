"""Hyperparameters and seeding for the rhetorical-role labeller."""
import random


def set_seed(seed=None):
    import numpy as np
    import torch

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


def _default_device():
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


class Config:

    pretrained_model = "law-ai/InLegalBERT"
    hidden_size = 768
    num_attention_heads = 8
    num_integration_heads = 4
    integration_kernel_size = 64
    dropout = 0.1
    integration_layers = 2
    integration_dropout = 0.1
    gradient_checkpointing = True

    num_classes = 13
    sent_max_length = 128
    max_sentences = 128
    eval_stride = 64

    batch_size = 8
    gradient_accumulation_steps = 1
    eval_batch_size = 8
    learning_rate = 2e-5
    head_lr = 1e-4
    integration_lr = 5e-4
    crf_lr = 1e-2
    num_epochs = 20
    early_stopping_patience = 4
    warmup_ratio = 0.1
    weight_decay = 0.01
    max_grad_norm = 1.0
    use_fp16 = True

    val_frac = 0.10
    split_seed = 16911

    bootstrap_resamples = 10_000
    bootstrap_seed = 16911
    bar = 0.010

    gold_min_paragraphs = 4
    random_draws = 20
    overlap_threshold = 0.5
    shingle_words = 8
    sketch_size = 200

    data_dir = "data"
    cache_path = "rr_cache_v1.pt"
    save_dir = "./checkpoints"
    log_dir = "./logs"

    device = _default_device()
    resume_checkpoint = False
    run_tag = None

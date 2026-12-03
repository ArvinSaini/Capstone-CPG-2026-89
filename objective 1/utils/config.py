"""Configuration and reproducibility utilities for the Integral Legal Transformer."""

import datetime
import random

import numpy as np
import torch


def set_seed(seed=None):
    """
    Set the global random seed. If seed is None, a random one is generated.
    The seed is printed and appended to seed_log.txt.
    """
    if seed is None:
        seed = random.randint(0, 99_999)

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # cuDNN autotune and TF32 matmul for speed. For full determinism set
    # benchmark=False and precision='highest'.
    torch.backends.cudnn.benchmark = True
    if hasattr(torch, 'set_float32_matmul_precision'):
        torch.set_float32_matmul_precision('medium')

    print(f"\nRandom seed: {seed} (recorded in seed_log.txt)")

    log_entry = f"{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | seed={seed}\n"
    with open("seed_log.txt", "a") as f:
        f.write(log_entry)

    return seed


class Config:
    """Hyperparameters and paths shared by all models."""

    # Model Architecture
    pretrained_model = "law-ai/InLegalBERT"
    hidden_size = 768
    num_attention_heads = 8
    num_integration_heads = 4
    integration_kernel_size = 64
    num_classes = 2
    dropout = 0.1
    max_length = 512
    max_chunks = 24

    # Integration Module Hyperparameters
    integration_temperature = 1.0
    use_global_integration = True
    integration_layers = 2
    integration_dropout = 0.1             # dropout on the kernel weights and kernel output

    # Training
    batch_size = 28
    gradient_accumulation_steps = 1
    learning_rate = 2e-5
    integration_lr = 5e-4                 # higher learning rate for the integration layers
    num_epochs = 10
    warmup_ratio = 0.1
    weight_decay = 0.01
    max_grad_norm = 1.0
    label_smoothing = 0.1
    use_fp16 = True                       # mixed-precision training
    early_stopping_patience = 3
    # A linear LR schedule is used: cosine keeps the LR high mid-training,
    # which can cause validation F1 dips that trigger early stopping.

    # Data
    train_split = 0.8
    val_split = 0.1
    test_split = 0.1

    # Paths
    save_dir = "./checkpoints"
    log_dir = "./logs"
    dataset_path = "/workspace/pdfs/Supreme_Court_of_India"
    delhi_path = "/workspace/pdfs/Delhi_High_Court"

    # Device
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Training Resumption
    resume_checkpoint = False

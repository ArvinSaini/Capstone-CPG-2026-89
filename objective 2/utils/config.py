"""Configuration and reproducibility utilities for the Integral Legal Transformer."""

import datetime
import os
import random

import numpy as np
import torch

# Output folders, relative to the project root
RESULTS_DIR = "results"
PROBS_DIR = "probs"


def results_path(name):
    """Path of a results JSON file."""
    os.makedirs(RESULTS_DIR, exist_ok=True)
    return os.path.join(RESULTS_DIR, name)


def probs_path(name):
    """Path of a saved-probabilities file."""
    os.makedirs(PROBS_DIR, exist_ok=True)
    return os.path.join(PROBS_DIR, name)


def set_seed(seed=None):
    """Set the global random seed (a random one if None) and log it to seed_log.txt."""
    if seed is None:
        seed = random.randint(0, 99_999)

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # Speed flags; for full determinism set benchmark=False and precision='highest'
    torch.backends.cudnn.benchmark = True
    if hasattr(torch, 'set_float32_matmul_precision'):
        torch.set_float32_matmul_precision('medium')

    print(f"\nRandom seed: {seed} (record this value to reproduce the run)")

    log_entry = f"{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | seed={seed}\n"
    with open("seed_log.txt", "a") as f:
        f.write(log_entry)

    return seed


class Config:
    """Configuration for the Integral Transformer."""

    # Model architecture
    pretrained_model = "law-ai/InLegalBERT"
    hidden_size = 768
    num_attention_heads = 8
    num_integration_heads = 4
    integration_kernel_size = 64
    num_classes = 10                      # the 10 areas of law
    dropout = 0.1
    max_length = 512
    max_chunks = 48

    # Integration module
    integration_temperature = 1.0
    use_global_integration = True
    integration_layers = 2
    integration_dropout = 0.1             # kernel-weight and output dropout
    integration_mode = "serial"           # "serial", "parallel" or "additive"
    branch_stats_docs = 200               # validation subset for the kernel-activity log
    gate_init_bias = -1.0                 # negative = gate starts by trusting attention

    # Training
    batch_size = 14                       # x accumulation 2 = 28 documents per optimizer step
    gradient_accumulation_steps = 2
    learning_rate = 2e-5
    integration_lr = 5e-4                 # higher LR for the integration kernel

    # Kernel variants, all off by default
    kernel_v2 = False
    gate_fast_lr = False
    centre_delta = False
    # Readout over chunks: "max", "mean" or "per_area"
    readout = "max"
    num_epochs = 25                      # changing this changes the LR schedule
    warmup_ratio = 0.1
    weight_decay = 0.01
    max_grad_norm = 1.0
    label_smoothing = 0.0                 # not used for multi-label BCE
    # Multi-label: one sigmoid per area; rare areas are up-weighted by pos_weight
    decision_threshold = 0.5
    use_pos_weight = True
    max_pos_weight = 20.0                 # cap on pos_weight
    # Probability that a training document is shown with citations unmasked
    train_unmasked_p = 0.3
    chunk_dropout = 0.0                   # training-time chunk-mask dropout
    use_fp16 = True
    early_stopping_patience = 4
    # Chunk-count bins for length-stratified reporting, (lo, hi) inclusive
    length_bins = ((1, 2), (3, 6), (7, 12), (13, 10_000))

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

    # Resume from checkpoint
    resume_checkpoint = False

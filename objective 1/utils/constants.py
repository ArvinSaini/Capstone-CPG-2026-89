"""Shared constants that do not depend on torch.

MODEL_NAMES is defined here so that the plotting helpers in evaluation/evaluation.py
can be imported without torch installed.
"""

MODEL_NAMES = ['integral', 'self_attention', 'truncation', 'meanpool']

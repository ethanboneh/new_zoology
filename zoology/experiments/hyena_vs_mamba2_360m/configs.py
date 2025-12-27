"""
Multi-Head Hyena vs Mamba2 at 360M Scale - MQAR Comparison

Goal: Show that Multi-Head Hyena with enough heads can match Mamba2 quality
on associative recall tasks.

Uses MultiHeadHyenaOperator which properly implements multi-headed convolution
with FFT convolution across heads.

This config creates a systematic comparison at multiple scales leading up to ~360M params:
- Small (10M): d_model=512, n_layers=4  
- Medium (50M): d_model=768, n_layers=8
- Large (150M): d_model=1024, n_layers=12
- XLarge (360M): d_model=1536, n_layers=16

For each scale:
- MultiHeadHyena with num_heads scaling from 1 up to seq_len
  - This tests the hypothesis that quality scales with filter count
  - At num_heads=seq_len, we have one filter per sequence position (maximum expressivity)
- Mamba2 as baseline

Reference: https://huggingface.co/hazyresearch/based-360m
"""
import uuid
import numpy as np
from zoology.config import TrainConfig, ModelConfig, DataConfig, LoggerConfig
from zoology.data.associative_recall import MQARConfig


sweep_id = uuid.uuid4().hex[:6]
sweep_name = f"multihead_hyena_vs_mamba2_{sweep_id}"

VOCAB_SIZE = 8_192

# ============================================================================
# Model Scale Configurations
# Approximate parameter counts (excluding embeddings):
#   params ≈ n_layers * (12 * d_model^2) for transformer-style
# ============================================================================

SCALES = {
    "small": {"d_model": 512, "n_layers": 4},      # ~10M params
    "medium": {"d_model": 768, "n_layers": 8},     # ~50M params  
    "large": {"d_model": 1024, "n_layers": 12},    # ~150M params
    "xlarge": {"d_model": 1536, "n_layers": 16},   # ~360M params
}

# Multi-Head Hyena head configurations to sweep
# More heads = more conv filters = better recall (hypothesis)
# Scale all the way up to sequence length to test extreme filter counts
HYENA_NUM_HEADS_BASE = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]

# Mamba2 d_state configurations  
MAMBA2_D_STATES = [64, 128]

# Sequence lengths and corresponding KV pairs for MQAR
SEQUENCE_CONFIGS = [
    {"seq_len": 256, "num_kv_pairs": 16, "batch_size": 128},
    {"seq_len": 512, "num_kv_pairs": 32, "batch_size": 64},
    {"seq_len": 1024, "num_kv_pairs": 64, "batch_size": 32},
]

# Training hyperparameters
MAX_EPOCHS = 64
LEARNING_RATES = [1e-3, 3e-4]
NUM_TRAIN_EXAMPLES = 100_000
NUM_TEST_EXAMPLES = 3_000
SEEDS = [0, 1, 2]


def estimate_params(d_model: int, n_layers: int, vocab_size: int = 8192) -> int:
    """Rough parameter estimate for transformer-style model."""
    embed_params = vocab_size * d_model
    layer_params = n_layers * 12 * d_model * d_model
    return embed_params + layer_params


def get_valid_num_heads(d_model: int, seq_len: int) -> list:
    """
    Get valid num_heads values that:
    1. Divide d_model evenly (so head_dim is an integer)
    2. Are <= seq_len (max meaningful filter count)
    3. Result in head_dim >= 1
    """
    valid_heads = []
    for nh in HYENA_NUM_HEADS_BASE:
        if nh > seq_len:
            continue
        if d_model % nh != 0:
            continue
        head_dim = d_model // nh
        if head_dim < 1:
            continue
        valid_heads.append(nh)
    
    # Also add seq_len itself if it divides d_model (extreme case)
    if seq_len not in valid_heads and d_model % seq_len == 0:
        valid_heads.append(seq_len)
        valid_heads.sort()
    
    return valid_heads


def create_data_config(seq_len: int, num_kv_pairs: int, batch_size: int) -> DataConfig:
    """Create data configuration for MQAR task."""
    factory_kwargs = {
        "num_kv_pairs": num_kv_pairs,
        "train_power_a": 0.01,
        "test_power_a": 0.01,
        "random_non_queries": False
    }
    
    return DataConfig(
        train_configs=[
            MQARConfig(
                num_examples=NUM_TRAIN_EXAMPLES,
                vocab_size=VOCAB_SIZE,
                input_seq_len=seq_len,
                **factory_kwargs
            )
        ],
        test_configs=[
            MQARConfig(
                num_examples=NUM_TEST_EXAMPLES,
                vocab_size=VOCAB_SIZE,
                input_seq_len=seq_len,
                **factory_kwargs
            )
        ],
        batch_size=batch_size,
        cache_dir="/tmp/zoology_cache",
    )


def create_multihead_hyena_config(
    scale_name: str,
    d_model: int,
    n_layers: int,
    num_heads: int,
    seq_len: int,
    num_kv_pairs: int,
    batch_size: int,
    learning_rate: float,
    seed: int,
) -> TrainConfig:
    """Create MultiHeadHyena model configuration."""
    
    # Skip invalid configurations
    if d_model % num_heads != 0:
        return None
    
    head_dim = d_model // num_heads
    
    # Use MultiHeadHyenaOperator - the proper multi-head implementation
    hyena_mixer = dict(
        name="zoology.mixers.hyena.MultiHeadHyenaOperator",
        kwargs={
            "l_max": seq_len,
            "num_heads": num_heads,
        }
    )
    
    model = ModelConfig(
        d_model=d_model,
        n_layers=n_layers,
        block_type="TransformerBlock",
        max_position_embeddings=0,
        vocab_size=VOCAB_SIZE,
        sequence_mixer=hyena_mixer,
        state_mixer=dict(name="torch.nn.Identity", kwargs={})
    )
    
    data = create_data_config(seq_len, num_kv_pairs, batch_size)
    
    run_id = f"mh_hyena_{scale_name}_D{d_model}_L{n_layers}_H{num_heads}_hdim{head_dim}_seq{seq_len}_lr{learning_rate:.0e}_seed{seed}"
    
    return TrainConfig(
        model=model,
        data=data,
        learning_rate=learning_rate,
        max_epochs=MAX_EPOCHS,
        seed=seed,
        run_id=run_id,
        sweep_id=sweep_name,
        logger=LoggerConfig(
            project_name="zoology-multihead-hyena-vs-mamba2",
            entity=None
        )
    )


def create_mamba2_config(
    scale_name: str,
    d_model: int,
    n_layers: int,
    d_state: int,
    seq_len: int,
    num_kv_pairs: int,
    batch_size: int,
    learning_rate: float,
    seed: int,
) -> TrainConfig:
    """Create Mamba2 model configuration."""
    
    mamba2_mixer = dict(
        name="zoology.mixers.mamba2.Mamba2",
        kwargs={
            "d_state": d_state,
        }
    )
    
    model = ModelConfig(
        d_model=d_model,
        n_layers=n_layers,
        block_type="Mamba2Block",
        max_position_embeddings=0,
        vocab_size=VOCAB_SIZE,
        sequence_mixer=mamba2_mixer,
        state_mixer=dict(name="torch.nn.Identity", kwargs={})
    )
    
    data = create_data_config(seq_len, num_kv_pairs, batch_size)
    
    run_id = f"mamba2_{scale_name}_D{d_model}_L{n_layers}_dstate{d_state}_seq{seq_len}_lr{learning_rate:.0e}_seed{seed}"
    
    return TrainConfig(
        model=model,
        data=data,
        learning_rate=learning_rate,
        max_epochs=MAX_EPOCHS,
        seed=seed,
        run_id=run_id,
        sweep_id=sweep_name,
        logger=LoggerConfig(
            project_name="zoology-multihead-hyena-vs-mamba2",
            entity=None
        )
    )


# ============================================================================
# Generate all configurations
# ============================================================================

configs = []

for scale_name, scale_config in SCALES.items():
    d_model = scale_config["d_model"]
    n_layers = scale_config["n_layers"]
    
    params_m = estimate_params(d_model, n_layers) / 1e6
    print(f"\n{scale_name.upper()}: d_model={d_model}, n_layers={n_layers}, ~{params_m:.1f}M params")
    
    for seq_config in SEQUENCE_CONFIGS:
        seq_len = seq_config["seq_len"]
        num_kv_pairs = seq_config["num_kv_pairs"]
        batch_size = seq_config["batch_size"]
        
        # Scale down batch size for larger models
        if scale_name == "large":
            batch_size = batch_size // 2
        elif scale_name == "xlarge":
            batch_size = batch_size // 4
        batch_size = max(batch_size, 8)
        
        # Get valid num_heads for this d_model and seq_len combo
        valid_num_heads = get_valid_num_heads(d_model, seq_len)
        print(f"  seq_len={seq_len}: valid num_heads = {valid_num_heads}")
        
        for lr in LEARNING_RATES:
            for seed in SEEDS:
                # Create MultiHeadHyena configs with varying num_heads (up to seq_len)
                for num_heads in valid_num_heads:
                    config = create_multihead_hyena_config(
                        scale_name=scale_name,
                        d_model=d_model,
                        n_layers=n_layers,
                        num_heads=num_heads,
                        seq_len=seq_len,
                        num_kv_pairs=num_kv_pairs,
                        batch_size=batch_size,
                        learning_rate=lr,
                        seed=seed,
                    )
                    if config is not None:
                        configs.append(config)
                
                # Create Mamba2 configs for comparison
                for d_state in MAMBA2_D_STATES:
                    config = create_mamba2_config(
                        scale_name=scale_name,
                        d_model=d_model,
                        n_layers=n_layers,
                        d_state=d_state,
                        seq_len=seq_len,
                        num_kv_pairs=num_kv_pairs,
                        batch_size=batch_size,
                        learning_rate=lr,
                        seed=seed,
                    )
                    configs.append(config)

print(f"\n{'='*60}")
print(f"Total configurations: {len(configs)}")
print(f"Sweep ID: {sweep_name}")
print(f"{'='*60}")

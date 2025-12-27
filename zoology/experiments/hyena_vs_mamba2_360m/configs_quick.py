"""
Multi-Head Hyena vs Mamba2 - QUICK TEST VERSION

A lighter version of the full experiment for fast validation.
Uses MultiHeadHyenaOperator (proper multi-head implementation).

Uses only:
- 1 scale (medium: d_model=768, n_layers=8)
- 1 seed
- 1 learning rate
- 1 sequence length (512)

Run this first to validate everything works before launching the full sweep.

Usage:
    python -m zoology.launch zoology/experiments/hyena_vs_mamba2_360m/configs_quick.py
"""
import uuid
from zoology.config import TrainConfig, ModelConfig, DataConfig, LoggerConfig
from zoology.data.associative_recall import MQARConfig


sweep_id = uuid.uuid4().hex[:6]
sweep_name = f"mh_hyena_vs_mamba2_quick_{sweep_id}"

VOCAB_SIZE = 8_192

# Single scale for quick test
D_MODEL = 768
N_LAYERS = 8

# Single sequence config
SEQ_LEN = 512
NUM_KV_PAIRS = 32
BATCH_SIZE = 64

# Multi-Head Hyena heads - scale up to seq_len
HYENA_NUM_HEADS = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]
# Filter to valid num_heads (must divide d_model)
HYENA_NUM_HEADS = [nh for nh in HYENA_NUM_HEADS if D_MODEL % nh == 0 and nh <= SEQ_LEN]

# Mamba2 baseline
MAMBA2_D_STATE = 64

# Training - single seed, single LR
MAX_EPOCHS = 64
LEARNING_RATE = 1e-3
SEED = 0
NUM_TRAIN_EXAMPLES = 100_000
NUM_TEST_EXAMPLES = 3_000


def create_data_config() -> DataConfig:
    factory_kwargs = {
        "num_kv_pairs": NUM_KV_PAIRS,
        "train_power_a": 0.01,
        "test_power_a": 0.01,
        "random_non_queries": False
    }
    
    return DataConfig(
        train_configs=[
            MQARConfig(
                num_examples=NUM_TRAIN_EXAMPLES,
                vocab_size=VOCAB_SIZE,
                input_seq_len=SEQ_LEN,
                **factory_kwargs
            )
        ],
        test_configs=[
            MQARConfig(
                num_examples=NUM_TEST_EXAMPLES,
                vocab_size=VOCAB_SIZE,
                input_seq_len=SEQ_LEN,
                **factory_kwargs
            )
        ],
        batch_size=BATCH_SIZE,
        cache_dir="/tmp/zoology_cache",
    )


configs = []
data = create_data_config()

print(f"Quick Test: d_model={D_MODEL}, n_layers={N_LAYERS}, seq_len={SEQ_LEN}")
print(f"Valid num_heads: {HYENA_NUM_HEADS}")

# MultiHeadHyena configs with varying num_heads
for num_heads in HYENA_NUM_HEADS:
    head_dim = D_MODEL // num_heads
    
    # Use MultiHeadHyenaOperator - the proper multi-head implementation
    hyena_mixer = dict(
        name="zoology.mixers.hyena.MultiHeadHyenaOperator",
        kwargs={
            "l_max": SEQ_LEN,
            "num_heads": num_heads,
        }
    )
    
    model = ModelConfig(
        d_model=D_MODEL,
        n_layers=N_LAYERS,
        block_type="TransformerBlock",
        max_position_embeddings=0,
        vocab_size=VOCAB_SIZE,
        sequence_mixer=hyena_mixer,
        state_mixer=dict(name="torch.nn.Identity", kwargs={})
    )
    
    run_id = f"mh_hyena_H{num_heads}_hdim{head_dim}"
    
    config = TrainConfig(
        model=model,
        data=data,
        learning_rate=LEARNING_RATE,
        max_epochs=MAX_EPOCHS,
        seed=SEED,
        run_id=run_id,
        sweep_id=sweep_name,
        logger=LoggerConfig(
            project_name="zoology-multihead-hyena-vs-mamba2-quick",
            entity=None
        )
    )
    configs.append(config)
    print(f"  Added: {run_id}")

# Mamba2 baseline
mamba2_mixer = dict(
    name="zoology.mixers.mamba2.Mamba2",
    kwargs={
        "d_state": MAMBA2_D_STATE,
    }
)

model = ModelConfig(
    d_model=D_MODEL,
    n_layers=N_LAYERS,
    block_type="Mamba2Block",
    max_position_embeddings=0,
    vocab_size=VOCAB_SIZE,
    sequence_mixer=mamba2_mixer,
    state_mixer=dict(name="torch.nn.Identity", kwargs={})
)

run_id = f"mamba2_dstate{MAMBA2_D_STATE}"

config = TrainConfig(
    model=model,
    data=data,
    learning_rate=LEARNING_RATE,
    max_epochs=MAX_EPOCHS,
    seed=SEED,
    run_id=run_id,
    sweep_id=sweep_name,
    logger=LoggerConfig(
        project_name="zoology-multihead-hyena-vs-mamba2-quick",
        entity=None
    )
)
configs.append(config)
print(f"  Added: {run_id}")

print(f"\nTotal configs: {len(configs)}")
print(f"Sweep ID: {sweep_name}")

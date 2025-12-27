"""
Multi-Head Hyena vs Mamba2 - XLARGE (360M) ONLY

Test just the biggest model scale using MultiHeadHyenaOperator:
- d_model=1536, n_layers=16 (~466M params)
- num_heads from 1 up to seq_len
- Single seed, single learning rate

Usage:
    python -m zoology.launch zoology/experiments/hyena_vs_mamba2_360m/configs_xlarge.py
    python -m zoology.launch zoology/experiments/hyena_vs_mamba2_360m/configs_xlarge.py -p
"""
import uuid
from zoology.config import TrainConfig, ModelConfig, DataConfig, LoggerConfig
from zoology.data.associative_recall import MQARConfig


sweep_id = uuid.uuid4().hex[:6]
sweep_name = f"mh_hyena_vs_mamba2_xlarge_{sweep_id}"

VOCAB_SIZE = 8_192

# XLARGE scale (~360M params)
D_MODEL = 1536
N_LAYERS = 16

# Sequence configs
SEQUENCE_CONFIGS = [
    {"seq_len": 256, "num_kv_pairs": 16, "batch_size": 32},
    {"seq_len": 512, "num_kv_pairs": 32, "batch_size": 16},
    {"seq_len": 1024, "num_kv_pairs": 64, "batch_size": 8},
]

# Multi-Head Hyena heads - scale up to seq_len
HYENA_NUM_HEADS_BASE = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]

# Mamba2 baseline
MAMBA2_D_STATE = 128

# Training - single seed, single LR for quick iteration
MAX_EPOCHS = 64
LEARNING_RATE = 3e-4  # Lower LR for larger model
SEED = 0
NUM_TRAIN_EXAMPLES = 100_000
NUM_TEST_EXAMPLES = 3_000


def get_valid_num_heads(d_model: int, seq_len: int) -> list:
    """Get valid num_heads that divide d_model and are <= seq_len."""
    valid = []
    for nh in HYENA_NUM_HEADS_BASE:
        if nh > seq_len:
            continue
        if d_model % nh != 0:
            continue
        valid.append(nh)
    # Add seq_len itself if valid
    if seq_len not in valid and d_model % seq_len == 0:
        valid.append(seq_len)
        valid.sort()
    return valid


def create_data_config(seq_len: int, num_kv_pairs: int, batch_size: int) -> DataConfig:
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


configs = []

print(f"XLARGE: d_model={D_MODEL}, n_layers={N_LAYERS}, ~466M params")

for seq_config in SEQUENCE_CONFIGS:
    seq_len = seq_config["seq_len"]
    num_kv_pairs = seq_config["num_kv_pairs"]
    batch_size = seq_config["batch_size"]
    
    data = create_data_config(seq_len, num_kv_pairs, batch_size)
    valid_num_heads = get_valid_num_heads(D_MODEL, seq_len)
    
    print(f"\n  seq_len={seq_len}: num_heads = {valid_num_heads}")
    
    # MultiHeadHyena configs
    for num_heads in valid_num_heads:
        head_dim = D_MODEL // num_heads
        
        # Use MultiHeadHyenaOperator - the proper multi-head implementation
        hyena_mixer = dict(
            name="zoology.mixers.hyena.MultiHeadHyenaOperator",
            kwargs={
                "l_max": seq_len,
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
        
        run_id = f"mh_hyena_xlarge_seq{seq_len}_H{num_heads}_hdim{head_dim}"
        
        config = TrainConfig(
            model=model,
            data=data,
            learning_rate=LEARNING_RATE,
            max_epochs=MAX_EPOCHS,
            seed=SEED,
            run_id=run_id,
            sweep_id=sweep_name,
            logger=LoggerConfig(
                project_name="zoology-multihead-hyena-vs-mamba2",
                entity=None
            )
        )
        configs.append(config)
        print(f"    {run_id}")
    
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
    
    run_id = f"mamba2_xlarge_seq{seq_len}_dstate{MAMBA2_D_STATE}"
    
    config = TrainConfig(
        model=model,
        data=data,
        learning_rate=LEARNING_RATE,
        max_epochs=MAX_EPOCHS,
        seed=SEED,
        run_id=run_id,
        sweep_id=sweep_name,
        logger=LoggerConfig(
            project_name="zoology-multihead-hyena-vs-mamba2",
            entity=None
        )
    )
    configs.append(config)
    print(f"    {run_id}")

print(f"\n{'='*60}")
print(f"Total configs: {len(configs)}")
print(f"Sweep ID: {sweep_name}")
print(f"{'='*60}")

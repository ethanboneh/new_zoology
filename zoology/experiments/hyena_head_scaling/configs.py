"""
Hyena Head Scaling Experiment Configuration

This config generates a sweep over:
- sequence_length ∈ {64, 128, 256, 512}
- d_model ∈ {64, 128, 256, 512}
- num_heads ∈ {1, 2, 4, 8}
- seed ∈ {0, 1, 2}

Total: 4 × 4 × 4 × 3 = 192 runs

Task: Multi-Query Associative Recall (MQAR)
Architecture: Hyena
"""
import uuid
from zoology.config import TrainConfig, ModelConfig, DataConfig, LoggerConfig
from zoology.data.associative_recall import MQARConfig


sweep_id = uuid.uuid4().hex[:6]
sweep_name = f"hyena_head_scaling_{sweep_id}"

VOCAB_SIZE = 8_192

# Fixed hyperparameters
N_LAYERS = 2
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 0.1
MAX_EPOCHS = 64
NUM_TRAIN_EXAMPLES = 100_000
NUM_TEST_EXAMPLES = 3_000

# Sweep parameters
SEQUENCE_LENGTHS = [64, 128, 256, 512]
D_MODELS = [64, 128, 256, 512]
NUM_HEADS_LIST = [1, 2, 4, 8]
SEEDS = [0, 1, 2]

configs = []

for input_seq_len in SEQUENCE_LENGTHS:
    # Scale num_kv_pairs with sequence length (as done in original zoology paper)
    # Use a reasonable ratio: num_kv_pairs = input_seq_len // 8
    num_kv_pairs = max(4, input_seq_len // 16)
    
    # Adjust batch size based on sequence length to fit in memory
    if input_seq_len >= 512:
        batch_size = 128
    elif input_seq_len >= 256:
        batch_size = 256
    else:
        batch_size = 512

    factory_kwargs = {
        "num_kv_pairs": num_kv_pairs,
        "power_a": 0.01,
        "random_non_queries": False
    }

    data = DataConfig(
        train_configs=[
            MQARConfig(
                num_examples=NUM_TRAIN_EXAMPLES,
                vocab_size=VOCAB_SIZE,
                input_seq_len=input_seq_len,
                **factory_kwargs
            )
        ],
        test_configs=[
            MQARConfig(
                num_examples=NUM_TEST_EXAMPLES,
                vocab_size=VOCAB_SIZE,
                input_seq_len=input_seq_len,
                **factory_kwargs
            )
        ],
        batch_size=batch_size,
        cache_dir="/tmp/zoology_cache",
    )

    for d_model in D_MODELS:
        for num_heads in NUM_HEADS_LIST:
            # Skip invalid configurations where d_model is not divisible by num_heads
            if d_model % num_heads != 0:
                print(f"Skipping invalid config: d_model={d_model}, num_heads={num_heads}")
                continue

            for seed in SEEDS:
                hyena_mixer = dict(
                    name="zoology.mixers.hyena.Hyena",
                    kwargs={
                        "l_max": input_seq_len,
                        "num_heads": num_heads,
                    }
                )

                model = ModelConfig(
                    d_model=d_model,
                    n_layers=N_LAYERS,
                    block_type="TransformerBlock",
                    max_position_embeddings=0,  # Hyena doesn't need position embeddings
                    vocab_size=VOCAB_SIZE,
                    sequence_mixer=hyena_mixer,
                    state_mixer=dict(name="torch.nn.Identity", kwargs={})
                )

                run_id = f"hyena_L{input_seq_len}_D{d_model}_H{num_heads}_seed{seed}"
                
                config = TrainConfig(
                    model=model,
                    data=data,
                    learning_rate=LEARNING_RATE,
                    weight_decay=WEIGHT_DECAY,
                    max_epochs=MAX_EPOCHS,
                    seed=seed,
                    run_id=run_id,
                    sweep_id=sweep_name,
                    logger=LoggerConfig(
                        project_name="zoology-hyena-head-scaling",
                        entity=None  # Uses default wandb entity
                    )
                )
                configs.append(config)

print(f"Generated {len(configs)} configurations for sweep: {sweep_name}")


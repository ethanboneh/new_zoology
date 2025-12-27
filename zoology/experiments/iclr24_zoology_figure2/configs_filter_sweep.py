"""
Config to sweep only over the number of heads in Hyena architecture.

All other parameters are fixed - only num_heads varies (1, 2, 4, 8).
"""
import uuid
from zoology.config import TrainConfig, ModelConfig, DataConfig, LoggerConfig
from zoology.data.associative_recall import MQARConfig
from zoology.model import LanguageModel


sweep_id = uuid.uuid4().hex[:6]
sweep_name = "heads_sweep" + sweep_id


VOCAB_SIZE = 8_192

# Fixed parameters
input_seq_len = 128
num_kv_pairs = 8
d_model = 128  # Must be divisible by all num_heads values (1, 2, 4, 8)
learning_rate = 1e-3
batch_size = 512

factory_kwargs = {
    "num_kv_pairs": num_kv_pairs,
    "train_power_a": 0.01,
    "test_power_a": 0.01,
    "random_non_queries": False
}

data = DataConfig(
    train_configs=[MQARConfig(num_examples=100_000, vocab_size=VOCAB_SIZE, input_seq_len=input_seq_len, **factory_kwargs)],
    test_configs=[MQARConfig(num_examples=3_000, vocab_size=VOCAB_SIZE, input_seq_len=input_seq_len, **factory_kwargs)],
    batch_size=batch_size,
    cache_dir="/var/cr05_data/sabri_data/zoology",
    # cache_dir="", # TODO: add a directory to cache your data!
)

configs = []
# Only sweep over number of heads
for num_heads in [1,2,4,8]:
    hyena_mixer = dict(
        name="zoology.mixers.hyena.Hyena",
        kwargs={
            "l_max": input_seq_len,
            "num_heads": num_heads,
        }
    )

    model = ModelConfig(
        d_model=d_model,
        n_layers=2,
        block_type="TransformerBlock",
        max_position_embeddings=0,
        vocab_size=VOCAB_SIZE,
        sequence_mixer=hyena_mixer,
        state_mixer=dict(name="torch.nn.Identity", kwargs={})
    )
    config = TrainConfig(
        model=model,
        data=data,
        learning_rate=learning_rate,
        max_epochs=64,
        run_id=f"hyena-heads{num_heads}-dmodel{d_model}-seqlen{input_seq_len}-lr{learning_rate:.2e}",
        checkpoint_dir="./checkpoints",  # Save model checkpoints here
        logger=LoggerConfig(
            project_name="zoology",
            entity="ethanboneh-stanford-university"
        )
    )
    configs.append(config)

# Load the most recently trained model checkpoint and convert to hls4ml
import hls4ml
import torch
from pathlib import Path
import os

checkpoint_dir = Path("./checkpoints")
if checkpoint_dir.exists():
    # Find the most recently modified checkpoint file
    checkpoint_files = list(checkpoint_dir.glob("*.pt"))
    if checkpoint_files:
        # Sort by modification time, most recent first
        checkpoint_files.sort(key=lambda x: x.stat().st_mtime, reverse=True)
        latest_checkpoint = checkpoint_files[0]
        
        print(f"Loading checkpoint: {latest_checkpoint}")
        
        # Create model instance from the last config (should match the checkpoint)
        pytorch_model = LanguageModel(config=configs[-1].model)
        
        # Load the trained weights
        checkpoint = torch.load(latest_checkpoint, map_location='cpu')
        pytorch_model.load_state_dict(checkpoint['model_state_dict'])
        pytorch_model.eval()  # Set to evaluation mode
        
        print(f"Loaded trained model from {latest_checkpoint}")
        print(f"Model run_id: {checkpoint.get('run_id', 'unknown')}")
        
        # Convert to hls4ml
        # For hls4ml, input shape should be (batch_size, input_seq_len) for token IDs
        new_hls_config = hls4ml.utils.config_from_pytorch_model(
            pytorch_model,
            input_shape=(1, input_seq_len),  # (batch, seq_len) for token IDs
            granularity='name',
            default_precision='fixed<16,6>',
            backend='Catapult'
        )
        
        hls_model = hls4ml.converters.convert_from_pytorch_model(
            pytorch_model,
            hls_config=new_hls_config,
            output_dir="my_project_dir",
            io_type='io_stream',
            backend='Vitis'
        )
        
        print("Successfully converted trained model to hls4ml")
    else:
        print("No checkpoint files found in ./checkpoints/")
else:
    print("Checkpoint directory ./checkpoints/ does not exist. Train a model first.")
  
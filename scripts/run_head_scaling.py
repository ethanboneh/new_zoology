#!/usr/bin/env python
"""
Hyena Head Scaling Experiment Runner

This script runs a controlled sweep over:
- sequence_length ∈ {64, 128, 256, 512}
- d_model ∈ {64, 128, 256, 512}
- num_heads ∈ {1, 2, 4, 8}
- seed ∈ {0, 1, 2}

All experiments are logged to Weights & Biases (wandb) project: zoology-hyena-head-scaling

Usage:
    python scripts/run_head_scaling.py [--parallel] [--gpus 0,1,2,3] [--dry-run]
"""

import os
import sys
import argparse
from datetime import datetime
from pathlib import Path

# Add zoology to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from zoology.config import TrainConfig, ModelConfig, DataConfig, LoggerConfig
from zoology.data.associative_recall import MQARConfig
from zoology.train import train


def create_config(
    sequence_length: int,
    d_model: int,
    num_heads: int,
    seed: int,
    sweep_id: str,
    max_epochs: int = 64,
    learning_rate: float = 1e-3,
) -> TrainConfig:
    """Create a single training configuration."""
    
    # Validate d_model is divisible by num_heads
    assert d_model % num_heads == 0, \
        f"d_model ({d_model}) must be divisible by num_heads ({num_heads})"
    
    VOCAB_SIZE = 8_192
    N_LAYERS = 2
    WEIGHT_DECAY = 0.1
    NUM_TRAIN_EXAMPLES = 100_000
    NUM_TEST_EXAMPLES = 3_000
    
    # Scale num_kv_pairs with sequence length
    num_kv_pairs = max(4, sequence_length // 16)
    
    # Adjust batch size based on sequence length
    if sequence_length >= 512:
        batch_size = 128
    elif sequence_length >= 256:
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
                input_seq_len=sequence_length,
                **factory_kwargs
            )
        ],
        test_configs=[
            MQARConfig(
                num_examples=NUM_TEST_EXAMPLES,
                vocab_size=VOCAB_SIZE,
                input_seq_len=sequence_length,
                **factory_kwargs
            )
        ],
        batch_size=batch_size,
        cache_dir="/tmp/zoology_cache",
    )

    hyena_mixer = dict(
        name="zoology.mixers.hyena.Hyena",
        kwargs={
            "l_max": sequence_length,
            "num_heads": num_heads,
        }
    )

    model = ModelConfig(
        d_model=d_model,
        n_layers=N_LAYERS,
        block_type="TransformerBlock",
        max_position_embeddings=0,
        vocab_size=VOCAB_SIZE,
        sequence_mixer=hyena_mixer,
        state_mixer=dict(name="torch.nn.Identity", kwargs={})
    )

    run_id = f"hyena_L{sequence_length}_D{d_model}_H{num_heads}_lr{learning_rate:.0e}_seed{seed}"
    
    config = TrainConfig(
        model=model,
        data=data,
        learning_rate=learning_rate,
        weight_decay=WEIGHT_DECAY,
        max_epochs=max_epochs,
        seed=seed,
        run_id=run_id,
        sweep_id=sweep_id,
        logger=LoggerConfig(
            project_name="zoology-hyena-head-scaling",
            entity=None
        )
    )
    
    return config


def generate_all_configs(
    sweep_id: str,
    seq_lens: list = None,
    d_models: list = None,
    num_heads_list: list = None,
    seeds: list = None,
    max_epochs: int = 64,
    learning_rates: list = None,
):
    """Generate all configurations for the sweep."""
    SEQUENCE_LENGTHS = seq_lens or [64, 128, 256, 512]
    D_MODELS = d_models or [64, 128, 256, 512]
    NUM_HEADS_LIST = num_heads_list or [1, 2, 4, 8]
    SEEDS = seeds or [0, 1, 2]
    LEARNING_RATES = learning_rates or [1e-3]
    
    configs = []
    
    for seq_len in SEQUENCE_LENGTHS:
        for d_model in D_MODELS:
            for num_heads in NUM_HEADS_LIST:
                # Skip invalid configurations
                if d_model % num_heads != 0:
                    continue
                
                for lr in LEARNING_RATES:
                    for seed in SEEDS:
                        config = create_config(
                            sequence_length=seq_len,
                            d_model=d_model,
                            num_heads=num_heads,
                            seed=seed,
                            sweep_id=sweep_id,
                            max_epochs=max_epochs,
                            learning_rate=lr,
                        )
                        configs.append(config)
    
    return configs


def execute_config(config: TrainConfig):
    """Execute a single training run."""
    try:
        train(config=config)
        return config, None
    except Exception as e:
        import traceback
        return config, traceback.format_exc()


def main():
    parser = argparse.ArgumentParser(description="Run Hyena Head Scaling Experiment")
    parser.add_argument("--parallel", "-p", action="store_true", 
                        help="Run experiments in parallel using Ray")
    parser.add_argument("--gpus", type=str, default=None,
                        help="Comma-separated list of GPU IDs to use")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print configurations without running")
    parser.add_argument("--seq-lens", type=str, default="64,128,256,512",
                        help="Comma-separated sequence lengths to sweep")
    parser.add_argument("--d-models", type=str, default="64,128,256,512",
                        help="Comma-separated model dimensions to sweep")
    parser.add_argument("--num-heads", type=str, default="1,2,4,8",
                        help="Comma-separated number of heads to sweep")
    parser.add_argument("--seeds", type=str, default="0,1,2",
                        help="Comma-separated seeds to use")
    parser.add_argument("--max-epochs", type=int, default=64,
                        help="Maximum number of training epochs (default: 64)")
    parser.add_argument("--learning-rates", type=str, default="1e-3",
                        help="Comma-separated learning rates to sweep (default: 1e-3)")
    parser.add_argument("--single", type=str, default=None,
                        help="Run single config: seq_len,d_model,num_heads,seed")
    args = parser.parse_args()

    # Set GPU visibility
    if args.gpus is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpus

    # Generate sweep ID
    sweep_id = f"head_scaling_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    
    # Parse sweep parameters from command line
    seq_lens = [int(x) for x in args.seq_lens.split(",")]
    d_models = [int(x) for x in args.d_models.split(",")]
    num_heads_list = [int(x) for x in args.num_heads.split(",")]
    seeds = [int(x) for x in args.seeds.split(",")]
    learning_rates = [float(x) for x in args.learning_rates.split(",")]
    
    # Handle single run mode
    if args.single:
        parts = [int(x) for x in args.single.split(",")]
        if len(parts) != 4:
            print("Error: --single requires format: seq_len,d_model,num_heads,seed")
            sys.exit(1)
        seq_len, d_model, num_heads, seed = parts
        configs = [create_config(seq_len, d_model, num_heads, seed, sweep_id, args.max_epochs)]
    else:
        # Generate configs with specified parameters
        configs = generate_all_configs(
            sweep_id=sweep_id,
            seq_lens=seq_lens,
            d_models=d_models,
            num_heads_list=num_heads_list,
            seeds=seeds,
            max_epochs=args.max_epochs,
            learning_rates=learning_rates,
        )
    
    print(f"{'='*60}")
    print(f"Hyena Head Scaling Experiment")
    print(f"{'='*60}")
    print(f"Sweep ID: {sweep_id}")
    print(f"Total configurations: {len(configs)}")
    print(f"Max epochs: {args.max_epochs}")
    print(f"Learning rates: {learning_rates}")
    print(f"W&B Project: zoology-hyena-head-scaling")
    print(f"{'='*60}")
    
    if args.dry_run:
        print("\nDRY RUN - Configurations that would be run:")
        for i, config in enumerate(configs):
            print(f"  {i+1}. {config.run_id}")
        return

    # Run experiments
    if args.parallel and len(configs) > 1:
        try:
            import ray
            os.environ["RAY_memory_monitor_refresh_ms"] = "0"
            ray.init(ignore_reinit_error=True, log_to_driver=False)
            
            print(f"\nRunning {len(configs)} configs in parallel with Ray...")
            
            remote = ray.remote(num_gpus=1)(execute_config)
            futures = [remote.remote(config) for config in configs]
            
            completed = 0
            failed = 0
            total = len(configs)
            
            while futures:
                complete, futures = ray.wait(futures)
                for config, error in ray.get(complete):
                    if error is not None:
                        failed += 1
                        print(f"\nFAILED: {config.run_id}")
                        print(error)
                    else:
                        print(f"\nCompleted: {config.run_id}")
                    completed += 1
                print(f"Progress: {completed}/{total} ({completed/total:.1%}) - {failed} failed")
            
            ray.shutdown()
            
        except ImportError:
            print("Ray not installed. Running sequentially...")
            args.parallel = False
    
    if not args.parallel:
        print(f"\nRunning {len(configs)} configs sequentially...")
        for i, config in enumerate(configs):
            print(f"\n{'='*40}")
            print(f"Run {i+1}/{len(configs)}: {config.run_id}")
            print(f"{'='*40}")
            
            config, error = execute_config(config)
            if error:
                print(f"FAILED: {error}")
            else:
                print(f"Completed: {config.run_id}")

    print(f"\n{'='*60}")
    print("Experiment sweep complete!")
    print(f"View results at: https://wandb.ai/your-entity/zoology-hyena-head-scaling")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()


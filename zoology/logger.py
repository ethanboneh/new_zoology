from pathlib import Path
from typing import List, Optional

import wandb
from torch.nn import Module

from zoology.model import LanguageModel
from zoology.config import LoggerConfig, TrainConfig


class WandbLogger:
    def __init__(
        self, 
        config: TrainConfig, 
        tags: Optional[List[str]] = None,
        job_type: str = None
    ):
        if config.logger.project_name is None:
            print("No logger specified, skipping...")
            self.no_logger = True
            return
        self.no_logger = False
        
        # Build tags from config if not provided
        if tags is None:
            tags = []
        
        # Try to extract model name and key params for tags
        if config.model.sequence_mixer is not None:
            mixer_name = config.model.sequence_mixer.name.split(".")[-1].lower()
            tags.append(mixer_name)
            
            # Add num_heads tag if present
            if "num_heads" in config.model.sequence_mixer.kwargs:
                num_heads = config.model.sequence_mixer.kwargs["num_heads"]
                tags.append(f"heads={num_heads}")
        
        # Add d_model and sequence length tags
        tags.append(f"d_model={config.model.d_model}")
        if config.data.train_configs:
            seq_len = config.data.train_configs[0].input_seq_len
            tags.append(f"seq={seq_len}")
        
        self.run = wandb.init(
            name=config.run_id,
            entity=config.logger.entity,
            project=config.logger.project_name,
            tags=tags,
            job_type=job_type,
            config=self._extract_flat_config(config),
            mode="online",
            reinit=True,
        )

    def _extract_flat_config(self, config: TrainConfig) -> dict:
        """Extract a flat dictionary of key config values for wandb.config"""
        flat_config = {
            "model_name": "hyena" if config.model.sequence_mixer and "hyena" in config.model.sequence_mixer.name.lower() else "unknown",
            "d_model": config.model.d_model,
            "n_layers": config.model.n_layers,
            "vocab_size": config.model.vocab_size,
            "learning_rate": config.learning_rate,
            "weight_decay": config.weight_decay,
            "max_epochs": config.max_epochs,
            "seed": config.seed,
            "batch_size": config.data.batch_size if isinstance(config.data.batch_size, int) else config.data.batch_size[0],
        }
        
        # Extract sequence mixer kwargs
        if config.model.sequence_mixer:
            for key, value in config.model.sequence_mixer.kwargs.items():
                flat_config[f"mixer_{key}"] = value
            # Ensure num_heads is directly accessible
            if "num_heads" in config.model.sequence_mixer.kwargs:
                flat_config["num_heads"] = config.model.sequence_mixer.kwargs["num_heads"]
        
        # Extract data config
        if config.data.train_configs:
            flat_config["sequence_length"] = config.data.train_configs[0].input_seq_len
            flat_config["num_train_examples"] = config.data.train_configs[0].num_examples
        if config.data.test_configs:
            flat_config["num_test_examples"] = config.data.test_configs[0].num_examples
            
        return flat_config

    def log_config(self, config: TrainConfig):
        if self.no_logger:
            return
        self.run.config.update(config.model_dump(), allow_val_change=True)

    def log_model(
        self, 
        model: LanguageModel,
        config: TrainConfig
    ):
        if self.no_logger:
            return
        
        max_seq_len = max([c.input_seq_len for c in config.data.test_configs])
        wandb.log(
            {
                "num_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
                "state_size": model.state_size(sequence_length=max_seq_len),
            }
        )
        wandb.watch(model)

    def log(self, metrics: dict):
        if self.no_logger:
            return
        wandb.log(metrics)
    
    def log_final_accuracy(self, accuracy: float):
        """Log final accuracy to wandb summary for easy querying"""
        if self.no_logger:
            return
        wandb.summary["final_accuracy"] = accuracy
    
    def log_artifact(self, artifact_path: str, artifact_name: str, artifact_type: str = "figure"):
        """Log an artifact (e.g., figure) to wandb"""
        if self.no_logger:
            return
        artifact = wandb.Artifact(artifact_name, type=artifact_type)
        artifact.add_file(artifact_path)
        self.run.log_artifact(artifact)
    
    def finish(self):
        if self.no_logger:
            return
        self.run.finish()

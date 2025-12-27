# Hyena vs Mamba2 at 360M Scale - MQAR Comparison

## Goal

Demonstrate that a convolution-based model (Hyena) can match Mamba2's quality on associative recall tasks when given enough convolutional filters (heads), even if it may be slower due to the increased filter count.

This experiment validates the hypothesis from the Zoology paper: **quality is achievable with convolutions, but requires more filters/heads**.

## Reference Models

- [hazyresearch/based-360m](https://huggingface.co/hazyresearch/based-360m) - Based (linear attention) at 360M
- [hazyresearch/mamba-360m](https://huggingface.co/hazyresearch/mamba-360m) - Mamba at 360M  
- [hazyresearch/attn-360m](https://huggingface.co/hazyresearch/attn-360m) - Attention (Llama) at 360M

All trained on 10B tokens of The Pile.

## Experiment Design

### Model Scales

| Scale | d_model | n_layers | ~Params |
|-------|---------|----------|---------|
| Small | 512 | 4 | 10M |
| Medium | 768 | 8 | 50M |
| Large | 1024 | 12 | 150M |
| XLarge | 1536 | 16 | 360M |

### Architectures

1. **Hyena** with varying `num_heads`: [1, 2, 4, 8, 16, 32]
   - More heads = more conv filters = better recall capacity
   
2. **Mamba2** with `d_state`: [64, 128]
   - Baseline for comparison

### Task: Multi-Query Associative Recall (MQAR)

| Sequence Length | KV Pairs | Batch Size |
|-----------------|----------|------------|
| 256 | 16 | 128 |
| 512 | 32 | 64 |
| 1024 | 64 | 32 |

## Running the Experiment

### Full sweep (parallel with Ray)
```bash
python -m zoology.launch zoology/experiments/hyena_vs_mamba2_360m/configs.py -p
```

### Sequential (single GPU)
```bash
python -m zoology.launch zoology/experiments/hyena_vs_mamba2_360m/configs.py
```

### Specific scale only
Edit `configs.py` and filter `SCALES`:
```python
SCALES = {
    "small": {"d_model": 512, "n_layers": 4},
    # Comment out larger scales for faster iteration
}
```

## Expected Results

If the hypothesis is correct:
1. **Hyena with 1-2 heads** should underperform Mamba2
2. **Hyena with 8-16 heads** should approach Mamba2 performance
3. **Hyena with 32 heads** should match or exceed Mamba2 on MQAR

The trade-off: more heads = better quality but slower inference.

## Analyzing Results

Results are logged to WandB project: `zoology-hyena-vs-mamba2`

Key metrics to plot:
- `valid/accuracy` vs `num_heads` (for Hyena) at each scale
- Compare against Mamba2 baseline accuracy at same scale
- Parameter count vs accuracy (efficiency frontier)

```python
# Example WandB query
import wandb
api = wandb.Api()
runs = api.runs("your-entity/zoology-hyena-vs-mamba2")
```

## Citation

If you use this experiment setup, please cite:

```bibtex
@article{zoology2023,
  title={Zoology: Measuring and Improving Recall in Efficient Language Models},
  author={Arora, Simran and Eyuboglu, Sabri and Timalsina, Aman and Johnson, Isys and Poli, Michael and Zou, James and Rudra, Atri and Ré, Christopher},
  journal={arXiv:2312.04927},
  year={2023}
}

@article{arora2024simple,
  title={Simple linear attention language models balance the recall-throughput tradeoff},
  author={Arora, Simran and Eyuboglu, Sabri and Zhang, Michael and others},
  journal={arXiv:2402.18668},
  year={2024}
}
```


# Testing More Convolutional Filters on MQAR

## Does the ICLR config already test this?

**Yes, partially!** The original `configs.py` already varies `d_model` from [64, 128, 256, 512], which controls the number of convolutional filters in `BaseConv`. However, it tests multiple model architectures, not just `base_conv`.

## Understanding Filter Count in BaseConv

In `BaseConv`, the number of filters equals `d_model` because:
- `ShortConvolution` uses depthwise convolution: `nn.Conv1d(in_channels=d_model, out_channels=d_model, groups=d_model)`
- Each channel gets its own filter, so `d_model` = number of filters

## How to Test the Hypothesis

### Option 1: Filter and Head Sweep (Recommended)

Use `configs_filter_sweep.py` which:
- Tests **`base_conv`** with varying `d_model` (filter count): [64, 128, 256, 512]
- Tests **`Hyena`** with varying `d_model` AND varying `num_heads`: [1, 2, 4, 8]
- This tests both:
  1. If more filters (higher d_model) improves MQAR performance
  2. How the number of heads interacts with filter count in Hyena

**To run:**
```bash
python -m zoology.launch zoology/experiments/iclr24_zoology_figure2/configs_filter_sweep.py -p
```

**To analyze results:**
- For `base_conv`: Plot accuracy vs. `d_model` (filter count) for each sequence length
- For `Hyena`: Plot accuracy vs. `d_model` for each `num_heads` configuration (similar to the image you showed)
- If the hypothesis is true, you should see:
  - Increasing accuracy with higher `d_model` (more filters)
  - Models with more heads achieving higher accuracy at smaller `d_model` values
  - Stronger effect of filter count for longer sequence lengths

### Option 2: Modify Original Configs

If you want to keep other architectures but expand the `d_model` range:

1. Edit `configs.py` line 46-51:
```python
for d_model in [
    32, 64, 96, 128, 192, 256, 384, 512, 768, 1024  # Expanded range
]:
```

2. Optionally filter to only `base_conv` by modifying line 123:
```python
for sequence_mixer in [
    "base_conv",  # Only test base_conv
]:
```

### Option 3: Filter Expansion (Advanced)

If you want to test more filters **without** increasing `d_model` (to keep other parameters constant), you'd need to:

1. Modify `BaseConv` to support a `filter_expansion` parameter
2. Modify `ShortConvolution` to use `out_channels = d_model * filter_expansion`
3. Add a projection layer to map back to `d_model`

This is more complex and may not be necessary if Option 1 answers your question.

## Expected Results

If more filters improve performance:
- Accuracy should increase with `d_model` (filter count)
- The improvement may plateau at some point
- Different sequence lengths may show different scaling

## Notes

- The original configs test `base_conv` on MQAR, but also test 6 other architectures
- `configs_filter_sweep.py` tests both `base_conv` and `Hyena` with varying heads
- For Hyena, `d_model` must be divisible by `num_heads` (the config automatically skips invalid combinations)
- Higher `d_model` also increases other parameters (projection size, etc.), so this tests the combined effect
- The Hyena experiments match the setup shown in your image (1, 2, 4, 8 heads across different d_model values)


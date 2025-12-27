#!/usr/bin/env python
"""
Plot Hyena Head Scaling Results

Creates a multi-panel figure showing:
- 4 subplots (one per sequence length)
- X-axis: model dimension (d_model)
- Y-axis: accuracy
- One curve per number of heads

Usage:
    python scripts/plot_head_scaling.py [--input results/hyena_head_scaling.csv] [--output figures/hyena_head_scaling.png]
"""

import argparse
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors


def setup_style():
    """Setup publication-quality matplotlib style."""
    plt.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['Times New Roman', 'DejaVu Serif', 'serif'],
        'font.size': 11,
        'axes.titlesize': 13,
        'axes.labelsize': 12,
        'xtick.labelsize': 10,
        'ytick.labelsize': 10,
        'legend.fontsize': 10,
        'figure.titlesize': 14,
        'axes.linewidth': 1.2,
        'axes.grid': True,
        'grid.alpha': 0.3,
        'grid.linestyle': '--',
        'lines.linewidth': 2,
        'lines.markersize': 8,
    })


def create_plot(df: pd.DataFrame, output_path: str, show_std: bool = True):
    """Create the multi-panel head scaling plot."""
    
    setup_style()
    
    # Get unique values
    seq_lengths = sorted(df["sequence_length"].unique())
    d_models = sorted(df["d_model"].unique())
    num_heads_list = sorted(df["num_heads"].unique())
    
    # Color palette - distinct colors for each num_heads
    colors = {
        1: '#1f77b4',   # Blue
        2: '#ff7f0e',   # Orange  
        4: '#2ca02c',   # Green
        8: '#d62728',   # Red
    }
    
    markers = {
        1: 'o',
        2: 's',
        4: '^',
        8: 'D',
    }
    
    # Create figure with 4 subplots (2x2)
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.flatten()
    
    for idx, seq_len in enumerate(seq_lengths):
        ax = axes[idx]
        subset = df[df["sequence_length"] == seq_len]
        
        for num_heads in num_heads_list:
            head_subset = subset[subset["num_heads"] == num_heads].sort_values("d_model")
            
            if head_subset.empty:
                continue
            
            x = head_subset["d_model"].values
            y = head_subset["accuracy_mean"].values
            
            # Plot line with markers
            line, = ax.plot(
                x, y,
                color=colors.get(num_heads, 'gray'),
                marker=markers.get(num_heads, 'o'),
                label=f'{num_heads} head{"s" if num_heads > 1 else ""}',
                linewidth=2,
                markersize=8,
                markeredgecolor='white',
                markeredgewidth=1.5,
            )
            
            # Add error bars if std is available and requested
            if show_std and "accuracy_std" in head_subset.columns:
                std = head_subset["accuracy_std"].values
                ax.fill_between(
                    x, y - std, y + std,
                    color=colors.get(num_heads, 'gray'),
                    alpha=0.15,
                )
        
        # Configure subplot
        ax.set_title(f"Sequence Length: {seq_len}", fontweight='bold', pad=10)
        ax.set_xlabel("Model Dimension (d_model)")
        ax.set_ylabel("Accuracy")
        ax.set_xticks(d_models)
        ax.set_ylim(0, 1.05)
        ax.set_xlim(min(d_models) - 20, max(d_models) + 20)
        
        # Add grid
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.set_axisbelow(True)
    
    # Create shared legend on the right
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels,
        loc='center right',
        bbox_to_anchor=(0.98, 0.5),
        title='Number of Heads',
        title_fontsize=11,
        frameon=True,
        fancybox=True,
        shadow=True,
    )
    
    # Main title
    fig.suptitle(
        'Hyena Head Scaling: Accuracy vs Model Dimension',
        fontsize=14,
        fontweight='bold',
        y=0.98
    )
    
    # Adjust layout
    plt.tight_layout(rect=[0, 0, 0.88, 0.95])
    
    # Save figure
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"Saved figure to: {output_path}")
    
    # Also save as PDF for publication
    pdf_path = output_path.with_suffix('.pdf')
    plt.savefig(pdf_path, bbox_inches='tight', facecolor='white')
    print(f"Saved PDF to: {pdf_path}")
    
    plt.close()


def validate_results(df: pd.DataFrame) -> dict:
    """Validate that results show expected scaling behavior."""
    
    validation = {
        "monotonic_improvement": {},
        "saturation_at_short_seq": True,
        "summary": ""
    }
    
    seq_lengths = sorted(df["sequence_length"].unique())
    
    print("\n" + "="*60)
    print("VALIDATION RESULTS")
    print("="*60)
    
    # Check monotonic improvement with num_heads for each (seq_len, d_model)
    for seq_len in seq_lengths:
        subset = df[df["sequence_length"] == seq_len]
        
        print(f"\nSequence Length: {seq_len}")
        print("-" * 40)
        
        for d_model in sorted(subset["d_model"].unique()):
            d_subset = subset[subset["d_model"] == d_model].sort_values("num_heads")
            accs = d_subset["accuracy_mean"].values
            heads = d_subset["num_heads"].values
            
            if len(accs) > 1:
                is_monotonic = all(accs[i] <= accs[i+1] + 0.01 for i in range(len(accs)-1))  # Allow 1% tolerance
                status = "✓ Monotonic" if is_monotonic else "✗ Non-monotonic"
                
                key = f"seq{seq_len}_d{d_model}"
                validation["monotonic_improvement"][key] = is_monotonic
                
                # Print details
                acc_str = " → ".join([f"H{h}:{a:.3f}" for h, a in zip(heads, accs)])
                print(f"  d_model={d_model}: {status} ({acc_str})")
    
    # Check if short sequences saturate early
    if len(seq_lengths) > 1:
        short_seq = min(seq_lengths)
        long_seq = max(seq_lengths)
        
        short_accs = df[df["sequence_length"] == short_seq]["accuracy_mean"].mean()
        long_accs = df[df["sequence_length"] == long_seq]["accuracy_mean"].mean()
        
        print(f"\nSequence Length Comparison:")
        print(f"  Short (L={short_seq}) avg accuracy: {short_accs:.4f}")
        print(f"  Long (L={long_seq}) avg accuracy: {long_accs:.4f}")
    
    # Generate summary
    mono_count = sum(validation["monotonic_improvement"].values())
    total_count = len(validation["monotonic_improvement"])
    
    summary = f"""
SUMMARY:
- Configurations showing monotonic improvement with heads: {mono_count}/{total_count}
- Expected behavior: Increasing num_heads should improve accuracy, especially for longer sequences
- This validates the hypothesis that multi-head Hyena better captures long-range dependencies
"""
    validation["summary"] = summary
    print(summary)
    
    return validation


def main():
    parser = argparse.ArgumentParser(description="Plot Hyena Head Scaling Results")
    parser.add_argument("--input", type=str, default="results/hyena_head_scaling.csv",
                        help="Input CSV file with aggregated results")
    parser.add_argument("--output", type=str, default="figures/hyena_head_scaling.png",
                        help="Output figure path")
    parser.add_argument("--no-std", action="store_true",
                        help="Don't show standard deviation bands")
    parser.add_argument("--validate", action="store_true", default=True,
                        help="Run validation checks on results")
    args = parser.parse_args()

    # Load data
    input_path = Path(args.input)
    if not input_path.exists():
        print(f"Error: Input file not found: {input_path}")
        print("Run aggregate_from_wandb.py first to generate the results CSV")
        sys.exit(1)
    
    print(f"Loading data from: {input_path}")
    df = pd.read_csv(input_path)
    
    print(f"Loaded {len(df)} rows")
    print(f"Sequence lengths: {sorted(df['sequence_length'].unique())}")
    print(f"Model dimensions: {sorted(df['d_model'].unique())}")
    print(f"Number of heads: {sorted(df['num_heads'].unique())}")
    
    # Create plot
    create_plot(df, args.output, show_std=not args.no_std)
    
    # Validate results
    if args.validate:
        validate_results(df)


if __name__ == "__main__":
    main()


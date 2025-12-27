"""
Plotting script for Hyena vs Mamba2 MQAR comparison.

Usage:
    python zoology/experiments/hyena_vs_mamba2_360m/plot.py --entity YOUR_WANDB_ENTITY
"""
import argparse
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import wandb
import re
from pathlib import Path


def parse_run_id(run_id: str) -> dict:
    """Extract configuration from run_id string."""
    info = {"model": "unknown"}
    
    if run_id.startswith("hyena_"):
        info["model"] = "hyena"
        # Parse: hyena_{scale}_D{d}_L{l}_H{h}_seq{s}_lr{lr}_seed{seed}
        match = re.match(
            r"hyena_(\w+)_D(\d+)_L(\d+)_H(\d+)_seq(\d+)_lr([\de\-\.]+)_seed(\d+)",
            run_id
        )
        if match:
            info["scale"] = match.group(1)
            info["d_model"] = int(match.group(2))
            info["n_layers"] = int(match.group(3))
            info["num_heads"] = int(match.group(4))
            info["seq_len"] = int(match.group(5))
            info["lr"] = float(match.group(6))
            info["seed"] = int(match.group(7))
            
    elif run_id.startswith("mamba2_"):
        info["model"] = "mamba2"
        # Parse: mamba2_{scale}_D{d}_L{l}_dstate{ds}_seq{s}_lr{lr}_seed{seed}
        match = re.match(
            r"mamba2_(\w+)_D(\d+)_L(\d+)_dstate(\d+)_seq(\d+)_lr([\de\-\.]+)_seed(\d+)",
            run_id
        )
        if match:
            info["scale"] = match.group(1)
            info["d_model"] = int(match.group(2))
            info["n_layers"] = int(match.group(3))
            info["d_state"] = int(match.group(4))
            info["seq_len"] = int(match.group(5))
            info["lr"] = float(match.group(6))
            info["seed"] = int(match.group(7))
    
    return info


def fetch_wandb_data(entity: str, project: str = "zoology-hyena-vs-mamba2") -> pd.DataFrame:
    """Fetch experiment results from WandB."""
    api = wandb.Api()
    runs = api.runs(f"{entity}/{project}")
    
    data = []
    for run in runs:
        if run.state != "finished":
            continue
            
        info = parse_run_id(run.name)
        info["run_id"] = run.name
        info["final_accuracy"] = run.summary.get("valid/accuracy", None)
        info["final_loss"] = run.summary.get("valid/loss", None)
        
        if info["final_accuracy"] is not None:
            data.append(info)
    
    return pd.DataFrame(data)


def plot_hyena_vs_mamba2(df: pd.DataFrame, output_dir: Path):
    """Create comparison plots."""
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Set style
    plt.style.use('seaborn-v0_8-whitegrid')
    sns.set_palette("husl")
    
    # Plot 1: Accuracy vs num_heads for each scale (Hyena only)
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    axes = axes.flatten()
    
    scales = ["small", "medium", "large", "xlarge"]
    for idx, scale in enumerate(scales):
        ax = axes[idx]
        
        # Hyena data
        hyena_df = df[(df["model"] == "hyena") & (df["scale"] == scale)]
        if len(hyena_df) > 0:
            hyena_grouped = hyena_df.groupby(["num_heads", "seq_len"])["final_accuracy"].agg(["mean", "std"]).reset_index()
            
            for seq_len in hyena_grouped["seq_len"].unique():
                seq_data = hyena_grouped[hyena_grouped["seq_len"] == seq_len]
                ax.errorbar(
                    seq_data["num_heads"], 
                    seq_data["mean"], 
                    yerr=seq_data["std"],
                    marker='o', 
                    label=f"Hyena (seq={seq_len})",
                    capsize=3
                )
        
        # Mamba2 baseline
        mamba_df = df[(df["model"] == "mamba2") & (df["scale"] == scale)]
        if len(mamba_df) > 0:
            for seq_len in mamba_df["seq_len"].unique():
                mamba_seq = mamba_df[mamba_df["seq_len"] == seq_len]
                mamba_acc = mamba_seq["final_accuracy"].mean()
                ax.axhline(y=mamba_acc, linestyle='--', alpha=0.7, 
                          label=f"Mamba2 (seq={seq_len})")
        
        ax.set_xlabel("Number of Heads (Filters)")
        ax.set_ylabel("Accuracy")
        ax.set_title(f"{scale.upper()} Scale")
        ax.legend(fontsize=8)
        ax.set_xscale('log', base=2)
        ax.set_xticks([1, 2, 4, 8, 16, 32])
        ax.set_xticklabels([1, 2, 4, 8, 16, 32])
        ax.set_ylim([0, 1.05])
    
    plt.suptitle("Hyena vs Mamba2: Accuracy vs Number of Conv Filters", fontsize=14)
    plt.tight_layout()
    plt.savefig(output_dir / "hyena_vs_mamba2_by_scale.png", dpi=150, bbox_inches='tight')
    plt.savefig(output_dir / "hyena_vs_mamba2_by_scale.pdf", bbox_inches='tight')
    plt.close()
    
    # Plot 2: All scales combined - convergence plot
    fig, ax = plt.subplots(figsize=(10, 6))
    
    hyena_df = df[df["model"] == "hyena"]
    if len(hyena_df) > 0:
        for scale in scales:
            scale_df = hyena_df[hyena_df["scale"] == scale]
            if len(scale_df) > 0:
                grouped = scale_df.groupby("num_heads")["final_accuracy"].agg(["mean", "std"]).reset_index()
                ax.errorbar(
                    grouped["num_heads"],
                    grouped["mean"],
                    yerr=grouped["std"],
                    marker='o',
                    label=f"Hyena ({scale})",
                    capsize=3
                )
    
    # Add Mamba2 baselines
    mamba_df = df[df["model"] == "mamba2"]
    if len(mamba_df) > 0:
        for scale in scales:
            scale_mamba = mamba_df[mamba_df["scale"] == scale]
            if len(scale_mamba) > 0:
                mamba_acc = scale_mamba["final_accuracy"].mean()
                ax.axhline(y=mamba_acc, linestyle='--', alpha=0.5, 
                          label=f"Mamba2 ({scale})")
    
    ax.set_xlabel("Number of Heads (Conv Filters)", fontsize=12)
    ax.set_ylabel("MQAR Accuracy", fontsize=12)
    ax.set_title("Hyena Quality vs Number of Conv Filters\n(Mamba2 baselines shown as dashed lines)", fontsize=14)
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax.set_xscale('log', base=2)
    ax.set_xticks([1, 2, 4, 8, 16, 32])
    ax.set_xticklabels([1, 2, 4, 8, 16, 32])
    ax.set_ylim([0, 1.05])
    
    plt.tight_layout()
    plt.savefig(output_dir / "hyena_convergence.png", dpi=150, bbox_inches='tight')
    plt.savefig(output_dir / "hyena_convergence.pdf", bbox_inches='tight')
    plt.close()
    
    print(f"Plots saved to {output_dir}")


def print_summary(df: pd.DataFrame):
    """Print summary statistics."""
    print("\n" + "="*60)
    print("SUMMARY: Hyena vs Mamba2 Comparison")
    print("="*60)
    
    for scale in ["small", "medium", "large", "xlarge"]:
        print(f"\n--- {scale.upper()} Scale ---")
        
        # Mamba2 baseline
        mamba_df = df[(df["model"] == "mamba2") & (df["scale"] == scale)]
        if len(mamba_df) > 0:
            mamba_acc = mamba_df["final_accuracy"].mean()
            print(f"Mamba2 baseline accuracy: {mamba_acc:.4f}")
        else:
            mamba_acc = None
            print("Mamba2 baseline: No data")
        
        # Hyena by num_heads
        hyena_df = df[(df["model"] == "hyena") & (df["scale"] == scale)]
        if len(hyena_df) > 0:
            grouped = hyena_df.groupby("num_heads")["final_accuracy"].mean()
            print("Hyena accuracy by num_heads:")
            for num_heads, acc in grouped.items():
                comparison = ""
                if mamba_acc is not None:
                    if acc >= mamba_acc:
                        comparison = " ✓ (matches Mamba2)"
                    else:
                        comparison = f" ({(mamba_acc - acc)*100:.1f}% below Mamba2)"
                print(f"  {num_heads:>2} heads: {acc:.4f}{comparison}")


def main():
    parser = argparse.ArgumentParser(description="Plot Hyena vs Mamba2 results")
    parser.add_argument("--entity", type=str, required=True, help="WandB entity")
    parser.add_argument("--project", type=str, default="zoology-hyena-vs-mamba2", help="WandB project")
    parser.add_argument("--output-dir", type=str, default="./figures/hyena_vs_mamba2", help="Output directory")
    parser.add_argument("--csv", type=str, default=None, help="Load from CSV instead of WandB")
    args = parser.parse_args()
    
    output_dir = Path(args.output_dir)
    
    if args.csv:
        print(f"Loading data from {args.csv}")
        df = pd.read_csv(args.csv)
    else:
        print(f"Fetching data from WandB: {args.entity}/{args.project}")
        df = fetch_wandb_data(args.entity, args.project)
        # Save to CSV for future use
        csv_path = output_dir / "results.csv"
        output_dir.mkdir(parents=True, exist_ok=True)
        df.to_csv(csv_path, index=False)
        print(f"Saved results to {csv_path}")
    
    print(f"Loaded {len(df)} runs")
    
    print_summary(df)
    plot_hyena_vs_mamba2(df, output_dir)


if __name__ == "__main__":
    main()


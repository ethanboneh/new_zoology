#!/usr/bin/env python
"""
Aggregate results from Weights & Biases for Hyena Head Scaling Experiment

This script:
1. Queries the wandb API for finished runs
2. Extracts config and final_accuracy
3. Aggregates by (sequence_length, d_model, num_heads)
4. Saves results to CSV

Usage:
    python scripts/aggregate_from_wandb.py [--project zoology-hyena-head-scaling] [--output results/hyena_head_scaling.csv]
"""

import os
import sys
import argparse
from pathlib import Path
import pandas as pd
import numpy as np

try:
    import wandb
except ImportError:
    print("Error: wandb not installed. Run: pip install wandb")
    sys.exit(1)


def fetch_runs_from_wandb(project: str, entity: str = None):
    """Fetch all finished runs from wandb project."""
    
    api = wandb.Api()
    
    # Build project path
    if entity:
        project_path = f"{entity}/{project}"
    else:
        project_path = project
    
    print(f"Fetching runs from: {project_path}")
    
    runs = api.runs(
        project_path,
        filters={"state": "finished"}
    )
    
    results = []
    for run in runs:
        try:
            # Extract config values
            config = run.config
            summary = run.summary._json_dict
            
            # Get sequence_length from multiple possible locations
            seq_len = (
                config.get("sequence_length") or 
                config.get("mixer_l_max") or
                config.get("data", {}).get("train_configs", [{}])[0].get("input_seq_len")
            )
            
            # Get d_model
            d_model = (
                config.get("d_model") or 
                config.get("model", {}).get("d_model")
            )
            
            # Get num_heads
            num_heads = (
                config.get("num_heads") or
                config.get("mixer_num_heads") or
                config.get("model", {}).get("sequence_mixer", {}).get("kwargs", {}).get("num_heads", 1)
            )
            
            # Get seed
            seed = config.get("seed", 0)
            
            # Get final accuracy
            final_accuracy = summary.get("final_accuracy") or summary.get("valid/accuracy", 0)
            
            if seq_len and d_model:
                results.append({
                    "run_id": run.id,
                    "run_name": run.name,
                    "sequence_length": int(seq_len),
                    "d_model": int(d_model),
                    "num_heads": int(num_heads) if num_heads else 1,
                    "seed": int(seed),
                    "final_accuracy": float(final_accuracy) if final_accuracy else 0.0,
                    "state": run.state,
                })
        except Exception as e:
            print(f"Warning: Could not parse run {run.id}: {e}")
            continue
    
    print(f"Found {len(results)} valid runs")
    return results


def aggregate_results(results: list) -> pd.DataFrame:
    """Aggregate results by (sequence_length, d_model, num_heads)."""
    
    df = pd.DataFrame(results)
    
    if df.empty:
        return df
    
    # Group by key parameters and compute statistics
    grouped = df.groupby(["sequence_length", "d_model", "num_heads"]).agg(
        accuracy_mean=("final_accuracy", "mean"),
        accuracy_std=("final_accuracy", "std"),
        accuracy_min=("final_accuracy", "min"),
        accuracy_max=("final_accuracy", "max"),
        num_seeds=("seed", "nunique"),
        seeds=("seed", lambda x: list(x)),
    ).reset_index()
    
    # Fill NaN std with 0 (for single seed runs)
    grouped["accuracy_std"] = grouped["accuracy_std"].fillna(0)
    
    return grouped


def create_diagnostic_table(df: pd.DataFrame):
    """Create and print a diagnostic table."""
    
    if df.empty:
        print("No data to display")
        return
    
    print("\n" + "="*80)
    print("DIAGNOSTIC TABLE: Mean Accuracy by Sequence Length, D_Model, and Num Heads")
    print("="*80)
    
    for seq_len in sorted(df["sequence_length"].unique()):
        print(f"\n--- Sequence Length: {seq_len} ---")
        subset = df[df["sequence_length"] == seq_len]
        
        pivot = subset.pivot_table(
            values="accuracy_mean",
            index="d_model",
            columns="num_heads",
            aggfunc="first"
        )
        
        # Format nicely
        pivot_str = pivot.round(4).to_string()
        print(pivot_str)
        
        # Check monotonicity with num_heads
        for d_model in sorted(subset["d_model"].unique()):
            d_subset = subset[subset["d_model"] == d_model].sort_values("num_heads")
            accs = d_subset["accuracy_mean"].values
            if len(accs) > 1:
                is_monotonic = all(accs[i] <= accs[i+1] for i in range(len(accs)-1))
                status = "✓" if is_monotonic else "✗"
                print(f"  d_model={d_model}: monotonic with heads? {status}")


def main():
    parser = argparse.ArgumentParser(description="Aggregate results from W&B")
    parser.add_argument("--project", type=str, default="zoology-hyena-head-scaling",
                        help="W&B project name")
    parser.add_argument("--entity", type=str, default=None,
                        help="W&B entity (username or team)")
    parser.add_argument("--output", type=str, default="results/hyena_head_scaling.csv",
                        help="Output CSV file path")
    parser.add_argument("--raw-output", type=str, default="results/hyena_head_scaling_raw.csv",
                        help="Output CSV file path for raw (non-aggregated) results")
    args = parser.parse_args()

    # Ensure output directory exists
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    raw_output_path = Path(args.raw_output)
    raw_output_path.parent.mkdir(parents=True, exist_ok=True)

    # Fetch runs from wandb
    print("Fetching runs from Weights & Biases...")
    results = fetch_runs_from_wandb(args.project, args.entity)
    
    if not results:
        print("No runs found! Make sure:")
        print("  1. The project name is correct")
        print("  2. Runs have finished (state='finished')")
        print("  3. You're logged in to wandb (wandb login)")
        sys.exit(1)
    
    # Save raw results
    raw_df = pd.DataFrame(results)
    raw_df.to_csv(raw_output_path, index=False)
    print(f"\nSaved raw results to: {raw_output_path}")
    
    # Aggregate results
    print("\nAggregating results...")
    aggregated_df = aggregate_results(results)
    
    # Save aggregated results
    aggregated_df.to_csv(output_path, index=False)
    print(f"Saved aggregated results to: {output_path}")
    
    # Print diagnostic table
    create_diagnostic_table(aggregated_df)
    
    print("\n" + "="*80)
    print("Aggregation complete!")
    print("="*80)


if __name__ == "__main__":
    main()


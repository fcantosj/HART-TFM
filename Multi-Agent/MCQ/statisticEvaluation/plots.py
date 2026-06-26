import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# 1) SUMMARY DATAFRAME WITH YOUR CURRENT RESULTS
# ============================================================

def build_summary_df():
    rows = [
        {
            "prompting_strategy": "Role-based",
            "generation_methodology": "Bloom",
            "overall_effect": True,
            "easy_medium_sig": False,
            "easy_hard_sig": True,
            "medium_hard_sig": True,
            "rho": 0.5645,
        },
        {
            "prompting_strategy": "Role-based",
            "generation_methodology": "Hybrid",
            "overall_effect": True,
            "easy_medium_sig": True,
            "easy_hard_sig": True,
            "medium_hard_sig": True,
            "rho": 0.6833,
        },
        {
            "prompting_strategy": "Role-based",
            "generation_methodology": "Semantic",
            "overall_effect": True,
            "easy_medium_sig": True,
            "easy_hard_sig": True,
            "medium_hard_sig": True,
            "rho": 0.5391,
        },
        {
            "prompting_strategy": "Few-shot",
            "generation_methodology": "Bloom",
            "overall_effect": False,
            "easy_medium_sig": False,
            "easy_hard_sig": False,
            "medium_hard_sig": False,
            "rho": 0.2094,
        },
        {
            "prompting_strategy": "Few-shot",
            "generation_methodology": "Hybrid",
            "overall_effect": True,
            "easy_medium_sig": False,
            "easy_hard_sig": True,
            "medium_hard_sig": True,
            "rho": 0.3813,
        },
        {
            "prompting_strategy": "Few-shot",
            "generation_methodology": "Semantic",
            "overall_effect": True,
            "easy_medium_sig": False,
            "easy_hard_sig": True,
            "medium_hard_sig": True,
            "rho": 0.3560,
        },
        {
            "prompting_strategy": "Hybrid prompting",
            "generation_methodology": "Bloom",
            "overall_effect": True,
            "easy_medium_sig": False,
            "easy_hard_sig": True,
            "medium_hard_sig": True,
            "rho": 0.4828,
        },
        {
            "prompting_strategy": "Hybrid prompting",
            "generation_methodology": "Hybrid",
            "overall_effect": True,
            "easy_medium_sig": True,
            "easy_hard_sig": True,
            "medium_hard_sig": False,
            "rho": 0.4346,
        },
        {
            "prompting_strategy": "Hybrid prompting",
            "generation_methodology": "Semantic",
            "overall_effect": True,
            "easy_medium_sig": False,
            "easy_hard_sig": True,
            "medium_hard_sig": True,
            "rho": 0.5354,
        },
    ]

    df = pd.DataFrame(rows)
    df["significant_pairs"] = (
        df["easy_medium_sig"].astype(int)
        + df["easy_hard_sig"].astype(int)
        + df["medium_hard_sig"].astype(int)
    )
    df["full_separation"] = df["significant_pairs"] == 3

    prompt_abbrev = {
        "Role-based": "RB",
        "Few-shot": "FS",
        "Hybrid prompting": "HP",
    }
    method_abbrev = {
        "Bloom": "BL",
        "Hybrid": "HY",
        "Semantic": "SE",
    }

    df["label"] = df.apply(
        lambda r: f"{prompt_abbrev[r['prompting_strategy']]}-{method_abbrev[r['generation_methodology']]}",
        axis=1,
    )

    return df


# ============================================================
# 2) LOAD RAW QUESTION-LEVEL DATA FROM YOUR JSON STRUCTURE
#    (adapted to your current folder convention)
# ============================================================

def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def create_full_df(base_dir="../data"):
    rows = []

    prompting_strategies = ["role-based", "few-shot", "hybrid"]
    generation_methodologies = ["bloom", "hybrid", "semantic"]
    levels = ["easy", "medium", "hard"]
    llms = ["Llama", "Phi", "Qwen"]

    for prompting in prompting_strategies:
        for generation in generation_methodologies:
            for level in levels:
                for llm in llms:
                    path = (
                        Path(base_dir)/f"evaluation-{llm}"/prompting/generation/f"{prompting}-{generation}-{level}.json"
                    )
                    if not path.exists():
                        print(f"WARNING: file not found -> {path}")
                        continue
                    data = load_json(path)
                    summary = data["summary"]
                    for question in data["questions"]:
                        # Capitalize properly: 'role-based' -> 'Role-based', 'few-shot' -> 'Few-shot', 'hybrid' -> 'Hybrid' or 'Hybrid prompting'
                        prompting_raw = summary["prompt_type"].lower()
                        generation_raw = summary["methodology"].lower()
                        
                        # Map to proper case
                        prompting_map = {
                            "role-based": "Role-based",
                            "few-shot": "Few-shot",
                            "hybrid": "Hybrid prompting"
                        }
                        generation_map = {
                            "bloom": "Bloom",
                            "hybrid": "Hybrid",
                            "semantic": "Semantic"
                        }
                        
                        rows.append(
                            {
                                "final_difficulty": question["final_difficulty"],
                                "level": summary["level"],
                                "prompting_strategy": prompting_map.get(prompting_raw, prompting_raw),
                                "generation_methodology": generation_map.get(generation_raw, generation_raw),
                                "llm": llm,
                            }
                        )

    df = pd.DataFrame(rows)

    return df

# ============================================================
# 4) HEATMAP
#    Columns: easy-medium, easy-hard, medium-hard, rho
# ============================================================

def plot_heatmap(summary_df, output_path="ordering_heatmap.png"):
    df = summary_df.copy()

    # Sort best to worst for readability
    # df = df.sort_values(
    #     by=["full_separation", "significant_pairs", "rho"],
    #     ascending=[False, False, False]
    # ).reset_index(drop=True)

    matrix = np.column_stack([
        df["easy_medium_sig"].astype(int).values,
        df["easy_hard_sig"].astype(int).values,
        df["medium_hard_sig"].astype(int).values,
        df["rho"].values,
    ])

    row_labels = df["label"].tolist()
    col_labels = ["E-M", "E-H", "M-H", "ρ"]

    fig, ax = plt.subplots(figsize=(7.5, 6))
    im = ax.imshow(matrix, aspect="auto")

    ax.set_xticks(np.arange(len(col_labels)))
    ax.set_yticks(np.arange(len(row_labels)))
    ax.set_xticklabels(col_labels)
    ax.set_yticklabels(row_labels)

    ax.set_xlabel("Pairwise separation / monotonicity")
    ax.set_ylabel("Configuration")
    ax.set_title("Difficulty ordering heatmap")

    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            if j < 3:
                text = "✓" if matrix[i, j] == 1 else "✗"
            else:
                text = f"{matrix[i, j]:.3f}"
            ax.text(j, i, text, ha="center", va="center", fontsize=10)

    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Value")

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()


# ============================================================
# 5) BOXPLOTS FOR SELECTED CONFIGURATIONS
#    Best for main text or appendix with 3 representative configs
# ============================================================

def plot_selected_boxplots(raw_df, output_path="ordering_boxplots.png"):
    selected_configs = [
        ("Role-based", "Hybrid", "RB-HY (best)"),
        ("Role-based", "Bloom", "RB-SE (partial separation)"),
        ("Few-shot", "Bloom", "FS-BL (failure case)"),
    ]

    level_order = ["easy", "medium", "hard"]

    fig, axes = plt.subplots(1, 3, figsize=(14, 5), sharey=True)

    for ax, (prompting, generation, title) in zip(axes, selected_configs):
        subset = raw_df[
            (raw_df["prompting_strategy"] == prompting) &
            (raw_df["generation_methodology"] == generation)
        ].copy()

        data_to_plot = [
            subset.loc[subset["level"] == level, "final_difficulty"].dropna().values
            for level in level_order
        ]

        ax.boxplot(data_to_plot, tick_labels=level_order)
        ax.set_title(title)
        ax.set_xlabel("Target level")
        ax.grid(True, alpha=0.25)

    axes[0].set_ylabel("Judged difficulty score")
    fig.suptitle("Question-level difficulty distributions for representative configurations")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()


# ============================================================
# 7) RUN EVERYTHING
# ============================================================

summary_df = build_summary_df()
print(summary_df)

plot_heatmap(summary_df, "ordering_heatmap.png")

raw_df = create_full_df(base_dir="../data")
print(raw_df.head())

plot_selected_boxplots(raw_df, "ordering_boxplots.png")
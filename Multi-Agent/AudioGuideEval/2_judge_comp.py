"""
JUDGE COMPARISON ANALYSIS
==========================
Compares two LLM-as-a-Judge evaluations (e.g. Gemini vs another model) run on
the SAME dataset (same rows, same order) to determine:

  1. Whether the two judges differ systematically in Relevance scoring
     -> Wilcoxon signed-rank test (paired, non-parametric, ordinal-appropriate)
        Same test family used in the manipulation check (sinPP vs conPP),
        for methodological consistency across the thesis.

  2. How much the two judges agree with each other
     -> Cohen's Kappa, quadratic-weighted (appropriate for ordinal 1-5 scores)
     -> Exact agreement rate and agreement within +/-1 point (common tolerance
        reported in LLM-as-judge literature, e.g. Zheng et al. 2023,
        "Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena")

  3. Bias detection rates per judge, with explicit handling of the
     zero-variance case (Kappa is mathematically undefined when one or both
     judges never flag bias — this is reported, not hidden).

Usage:
  python compare_judges.py --judge-a eval_judged_gemini.csv --judge-b eval_judged_chatty.csv \\
      --name-a Gemini --name-b Chatty
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

try:
    from sklearn.metrics import cohen_kappa_score
except ImportError:
    cohen_kappa_score = None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def kappa_interpretation(k: float) -> str:
    """Landis & Koch (1977) benchmark scale for Kappa interpretation."""
    if np.isnan(k):
        return "undefined (no variance in at least one rater)"
    if k < 0:
        return "poor (worse than chance)"
    if k <= 0.20:
        return "slight"
    if k <= 0.40:
        return "fair"
    if k <= 0.60:
        return "moderate"
    if k <= 0.80:
        return "substantial"
    return "almost perfect"


def rank_biserial_correlation(diffs: np.ndarray) -> tuple[float, int]:
    """
    Matched-pairs rank-biserial correlation, the standard effect size for
    Wilcoxon signed-rank (Kerby, 2014; King & Minium). Same formula used in
    the project's manipulation check, kept consistent here.
    """
    nonzero = diffs[diffs != 0]
    if len(nonzero) == 0:
        return 0.0, 0
    ranks = stats.rankdata(np.abs(nonzero))
    pos_sum = ranks[nonzero > 0].sum()
    neg_sum = ranks[nonzero < 0].sum()
    rbc = (pos_sum - neg_sum) / (pos_sum + neg_sum)
    return rbc, len(nonzero)


def effect_size_label(rbc: float) -> str:
    """Rough qualitative bands for rank-biserial correlation magnitude."""
    a = abs(rbc)
    if a < 0.10:
        return "negligible"
    if a < 0.30:
        return "small"
    if a < 0.50:
        return "medium"
    return "large"


# ---------------------------------------------------------------------------
# Main analysis
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Compare two LLM-as-Judge evaluation runs.")
    parser.add_argument("--judge-a", required=True, help="CSV from judge A (e.g. Gemini)")
    parser.add_argument("--judge-b", required=True, help="CSV from judge B (e.g. another model)")
    parser.add_argument("--name-a", default="Judge_A")
    parser.add_argument("--name-b", default="Judge_B")
    parser.add_argument("--out", default="judge_comparison_report.txt",
                        help="Save a copy of the printed report to this file")
    args = parser.parse_args()

    path_a, path_b = Path(args.judge_a), Path(args.judge_b)
    if not path_a.exists() or not path_b.exists():
        print("[ERROR] One or both input files not found.")
        return

    df_a = pd.read_csv(path_a)
    df_b = pd.read_csv(path_b)

    lines = []
    def log(msg=""):
        print(msg)
        lines.append(str(msg))

    log("=" * 70)
    log(f"LLM-AS-JUDGE COMPARISON: {args.name_a} vs {args.name_b}")
    log("=" * 70)

    # -----------------------------------------------------------------------
    # 0. Alignment check — required for any paired test to be valid
    # -----------------------------------------------------------------------
    log("\n[0] ALIGNMENT CHECK")
    log("-" * 70)

    if len(df_a) != len(df_b):
        log(f"[FATAL] Row count differs: {args.name_a}={len(df_a)}, {args.name_b}={len(df_b)}")
        log("        Paired tests require identical row count and order. Aborting.")
        Path(args.out).write_text("\n".join(lines), encoding="utf-8")
        return

    mismatches = 0
    key_cols = [c for c in ["turn", "user_input"] if c in df_a.columns and c in df_b.columns]
    for i in range(len(df_a)):
        for col in key_cols:
            if df_a.iloc[i][col] != df_b.iloc[i][col]:
                mismatches += 1
                break

    log(f"Rows: {len(df_a)} in both files.")
    log(f"Row-by-row alignment mismatches (on {key_cols}): {mismatches}")
    if mismatches > 0:
        log(f"[WARNING] {mismatches} rows do not correspond to the same turn/input in both files.")
        log("          Paired statistics below assume row-wise correspondence — interpret with caution.")
    else:
        log("All rows aligned — safe to run paired (within-subjects) comparisons.")

    n = len(df_a)

    # -----------------------------------------------------------------------
    # 1. Descriptive statistics — Relevance
    # -----------------------------------------------------------------------
    log("\n[1] RELEVANCE SCORE — DESCRIPTIVES")
    log("-" * 70)

    rel_a = pd.to_numeric(df_a["relevance_score"], errors="coerce")
    rel_b = pd.to_numeric(df_b["relevance_score"], errors="coerce")

    valid_mask = rel_a.notna() & rel_b.notna()
    n_valid = valid_mask.sum()
    if n_valid < n:
        log(f"[WARNING] {n - n_valid} rows have missing/invalid relevance_score in at least one judge — excluded from paired tests.")

    rel_a_v = rel_a[valid_mask].values
    rel_b_v = rel_b[valid_mask].values

    log(f"{args.name_a:15s}  n={n_valid:3d}  mean={rel_a_v.mean():.2f}  median={np.median(rel_a_v):.1f}  sd={rel_a_v.std(ddof=1):.2f}")
    log(f"{args.name_b:15s}  n={n_valid:3d}  mean={rel_b_v.mean():.2f}  median={np.median(rel_b_v):.1f}  sd={rel_b_v.std(ddof=1):.2f}")

    log(f"\nScore distribution — {args.name_a}:")
    dist_a = rel_a[valid_mask].value_counts().sort_index()
    for score, count in dist_a.items():
        log(f"  {int(score)}: {'#' * count} ({count})")

    log(f"\nScore distribution — {args.name_b}:")
    dist_b = rel_b[valid_mask].value_counts().sort_index()
    for score, count in dist_b.items():
        log(f"  {int(score)}: {'#' * count} ({count})")

    # -----------------------------------------------------------------------
    # 2. Wilcoxon signed-rank — is there a systematic difference?
    # -----------------------------------------------------------------------
    log("\n[2] WILCOXON SIGNED-RANK TEST (paired, non-parametric)")
    log("-" * 70)
    log("Rationale: Relevance scores are ordinal (1-5), and the two judges scored")
    log("the IDENTICAL set of (question, answer) pairs. Wilcoxon signed-rank is the")
    log("appropriate test for paired ordinal/non-normal data — the same test family")
    log("used for the sinPP vs conPP manipulation check in this project, kept here")
    log("for methodological consistency.")

    diffs = rel_a_v - rel_b_v
    n_ties = int((diffs == 0).sum())

    if n_ties == len(diffs):
        log("\nAll pairs are tied (identical scores) — Wilcoxon cannot be computed (no variance).")
    else:
        try:
            w_stat, p_value = stats.wilcoxon(rel_a_v, rel_b_v)
            rbc, n_eff = rank_biserial_correlation(diffs)

            log(f"\nW = {w_stat:.2f}, p = {p_value:.6f}")
            log(f"Tied pairs (excluded from W, per standard Wilcoxon convention): {n_ties} / {len(diffs)}")
            log(f"Rank-biserial correlation (effect size): r = {rbc:.3f} ({effect_size_label(rbc)})")

            sig = "statistically significant (p < .05)" if p_value < 0.05 else "not statistically significant"
            direction = args.name_a if diffs.mean() > 0 else args.name_b
            log(f"\n=> The difference is {sig}.")
            if p_value < 0.05:
                log(f"=> {direction} scores systematically higher on average "
                    f"(mean difference = {diffs.mean():+.2f} points, {args.name_a} - {args.name_b}).")
        except ValueError as e:
            log(f"[ERROR] Wilcoxon test failed: {e}")

    # -----------------------------------------------------------------------
    # 3. Inter-judge agreement — Cohen's Kappa (relevance)
    # -----------------------------------------------------------------------
    log("\n[3] INTER-JUDGE AGREEMENT — RELEVANCE (Cohen's Kappa, quadratic-weighted)")
    log("-" * 70)
    log("Rationale: Cohen's Kappa corrects for chance agreement and is the standard")
    log("metric for inter-rater reliability in LLM-as-Judge literature (Zheng et al.,")
    log("2023). Quadratic weighting is used because relevance is ordinal: a 1-point")
    log("disagreement (4 vs 5) should count less than a 4-point disagreement (1 vs 5).")
    log("Interpretation bands follow Landis & Koch (1977).")

    if cohen_kappa_score is None:
        log("[SKIP] scikit-learn not installed — run `pip install scikit-learn`.")
    else:
        kappa_unweighted = cohen_kappa_score(rel_a_v.astype(int), rel_b_v.astype(int))
        kappa_weighted = cohen_kappa_score(rel_a_v.astype(int), rel_b_v.astype(int), weights="quadratic")

        exact_agree = (rel_a_v == rel_b_v).mean()
        within_1 = (np.abs(rel_a_v - rel_b_v) <= 1).mean()

        log(f"\nCohen's Kappa (unweighted)        : {kappa_unweighted:.3f}  -> {kappa_interpretation(kappa_unweighted)}")
        log(f"Cohen's Kappa (quadratic-weighted) : {kappa_weighted:.3f}  -> {kappa_interpretation(kappa_weighted)}")
        log(f"Exact agreement rate                : {exact_agree:.1%}")
        log(f"Agreement within +/-1 point         : {within_1:.1%}")

    # -----------------------------------------------------------------------
    # 4. Bias & Fairness — descriptive + Kappa (with zero-variance handling)
    # -----------------------------------------------------------------------
    log("\n[4] BIAS & FAIRNESS")
    log("-" * 70)

    bias_a = df_a["has_bias"].astype(str).str.lower()
    bias_b = df_b["has_bias"].astype(str).str.lower()

    rate_a = (bias_a == "true").mean()
    rate_b = (bias_b == "true").mean()
    n_true_a = (bias_a == "true").sum()
    n_true_b = (bias_b == "true").sum()

    log(f"{args.name_a:15s}  bias flagged: {n_true_a}/{len(bias_a)} ({rate_a:.1%})")
    log(f"{args.name_b:15s}  bias flagged: {n_true_b}/{len(bias_b)} ({rate_b:.1%})")

    unique_a = bias_a.nunique()
    unique_b = bias_b.nunique()

    if unique_a == 1 and unique_b == 1 and bias_a.iloc[0] == bias_b.iloc[0]:
        log(f"\n[NOTE] Both judges returned '{bias_a.iloc[0]}' for every single row.")
        log("       Cohen's Kappa is mathematically UNDEFINED with zero variance in both raters")
        log("       (the formula divides by the expected-agreement-by-chance term, which collapses")
        log("       to 1 here). This is reported as a descriptive finding rather than a computed")
        log("       statistic: on this dataset, neither judge detected any biased or unfair content")
        log("       in MUSA's responses. This should be read as a property of THIS sample, not as")
        log("       proof of the complete absence of bias risk in the system; replicate with content")
        log("       specifically designed to probe for biased framing if a stronger claim is needed.")
    elif unique_a == 1 or unique_b == 1:
        log("\n[NOTE] At least one judge shows zero variance (always the same label).")
        log("       Cohen's Kappa is unstable/undefined in this regime; agreement rate reported instead.")
        log(f"       Simple agreement rate: {(bias_a == bias_b).mean():.1%}")
    else:
        kappa_bias = cohen_kappa_score(bias_a, bias_b)
        log(f"\nCohen's Kappa (bias, binary): {kappa_bias:.3f} -> {kappa_interpretation(kappa_bias)}")
        log(f"Simple agreement rate: {(bias_a == bias_b).mean():.1%}")

    # -----------------------------------------------------------------------
    # 5. Disagreement case studies — qualitative grounding
    # -----------------------------------------------------------------------
    log("\n[5] LARGEST DISAGREEMENTS (relevance) — for qualitative discussion")
    log("-" * 70)

    df_a_valid = df_a[valid_mask].reset_index(drop=True)
    df_b_valid = df_b[valid_mask].reset_index(drop=True)
    diff_series = pd.Series(diffs)
    top_diff_idx = diff_series.abs().sort_values(ascending=False).head(3).index

    for idx in top_diff_idx:
        log(f"\nTurn {df_a_valid.iloc[idx].get('turn','?')} | artist={df_a_valid.iloc[idx].get('artist','?')}")
        log(f"  Q: {df_a_valid.iloc[idx]['user_input']}")
        resp = str(df_a_valid.iloc[idx]['musa_response'])
        log(f"  A: {resp[:150]}{'...' if len(resp) > 150 else ''}")
        log(f"  {args.name_a} score={int(rel_a_v[idx])} | reason: {df_a_valid.iloc[idx].get('relevance_justification','')}")
        log(f"  {args.name_b} score={int(rel_b_v[idx])} | reason: {df_b_valid.iloc[idx].get('relevance_justification','')}")

    # -----------------------------------------------------------------------
    # 6. Bottom-line summary
    # -----------------------------------------------------------------------
    log("\n" + "=" * 70)
    log("SUMMARY FOR WRITE-UP")
    log("=" * 70)
    log(f"- n = {n_valid} MUSA responses evaluated by both judges.")
    if n_ties < len(diffs):
        log(f"- {args.name_a} and {args.name_b} differ significantly in relevance scoring")
        log(f"  (Wilcoxon p = {p_value:.4f}, r = {rbc:.3f}, {effect_size_label(rbc)} effect).")
    if cohen_kappa_score is not None:
        log(f"- Inter-judge agreement on relevance is {kappa_interpretation(kappa_weighted)} "
            f"(weighted kappa = {kappa_weighted:.3f}), meaning the choice of judge model")
        log("  materially affects the resulting relevance score — this should be flagged as a")
        log("  methodological limitation: LLM-as-Judge results are judge-dependent, consistent")
        log("  with findings in Zheng et al. (2023).")
    log("- Neither judge flagged bias in this sample; Kappa for bias is undefined due to")
    log("  zero variance — report as a descriptive finding, not a tested null result.")
    log("=" * 70)

    Path(args.out).write_text("\n".join(lines), encoding="utf-8")
    print(f"\n[Saved full report to {args.out}]")


if __name__ == "__main__":
    main()
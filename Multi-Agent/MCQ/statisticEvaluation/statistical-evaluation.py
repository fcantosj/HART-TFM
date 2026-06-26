import json
import pandas as pd
from scipy.stats import kruskal, spearmanr, f_oneway
from typing import Dict, List
from sklearn.metrics import cohen_kappa_score
import scikit_posthocs as sp

def load_file(path):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return data

def createDf():
    df_results = []

    for level in ["easy", "medium", "hard"]:
        for llm in ["Llama", "Phi", "Qwen"]:
            file = load_file(
                f"../data/evaluation-{llm}/{methodology}/{prompt_type}/{methodology}-{prompt_type}-{level}.json",
            )
            summary = file["summary"]
            for question in file["questions"]:
                df_results.append({
                    "final_difficulty": question["final_difficulty"],
                    "level": summary["level"],
                    "methodology": summary["methodology"],
                    "prompt_type": summary["prompt_type"],
                    "llm": llm
                })  

            print(f"Loaded: {methodology} - {prompt_type} - {level} - {llm} - difficulty: {summary['mean_difficulty']}")

    return pd.DataFrame(df_results)

def test_anova():
    df = createDf()

    groups = [
        df[(df["methodology"] == m) & (df["prompt_type"] == n) & (df["level"] == l)]["final_difficulty"].dropna().tolist()
        for m in df["methodology"].unique()
        for n in df["prompt_type"].unique()
        for l in df["level"].unique()
    ]

    # Eliminar grupos vacíos
    groups = [g for g in groups if len(g) > 0]

    if len(groups) < 2:
        return {"error": "Se necesitan al menos 2 grupos con datos para realizar ANOVA"}

    stat, pvalue = f_oneway(*groups)

    significant = pvalue < 0.05
    interpretation = (
        "✅ Existe al menos una diferencia significativa entre las medias de los niveles."
        if significant
        else "❌ No hay diferencias significativas entre las medias de los niveles."
    )

    return {
        "test": "One-way ANOVA",
        "statistic": round(float(stat), 4),
        "pvalue": round(float(pvalue), 6),
        "significant_at_0.05": significant,
        "interpretation": interpretation,
    }

def test_dunn_posthoc():
    df = createDf()

    levels_present = ["easy", "medium", "hard"]

    # Dunn con Bonferroni
    p_matrix = sp.posthoc_dunn(
        df, val_col="final_difficulty", group_col="level", p_adjust="bonferroni"
    )

    pairs_result = {}
    for i, lv1 in enumerate(levels_present):
        for lv2 in levels_present[i + 1:]:
            if lv1 in p_matrix.index and lv2 in p_matrix.columns:
                p = float(p_matrix.loc[lv1, lv2])
                pairs_result[f"{lv1} vs {lv2}"] = {
                    "pvalue_bonferroni": round(p, 6),
                    "significant": p < 0.05,
                    "interpretation": (
                        f"✅ {lv1} y {lv2} son significativamente distintos"
                        if p < 0.05
                        else f"❌ {lv1} y {lv2} NO se distinguen bien"
                    ),
                }

    return {"test": "Dunn post-hoc (Bonferroni)", "pairs": pairs_result}

def test_spearman():
    LEVEL_ORDER = {"easy": 1, "medium": 2, "hard": 3}
    df = createDf()

    df["ordinal_level"] = df["level"].map(LEVEL_ORDER)
    df = df.dropna(subset=["ordinal_level", "final_difficulty"])

    if len(df["final_difficulty"]) < 4:
        return {"error": "Datos insuficientes para Spearman (mínimo 4 observaciones)"}

    rho, pvalue = spearmanr(df["ordinal_level"], df["final_difficulty"])

    abs_rho = abs(rho)
    if abs_rho < 0.3:
        strength = "débil"
    elif abs_rho < 0.5:
        strength = "moderada"
    else:
        strength = "fuerte"

    significant = pvalue < 0.05
    interpretation = (
        f"✅ Correlación {strength} y significativa (ρ={rho:.3f}): "
        "el score sube consistentemente con el nivel."
        if significant and rho > 0
        else (
            f"⚠️  Correlación {strength} pero no significativa (p={pvalue:.4f})."
            if not significant
            else f"❌ Correlación negativa (ρ={rho:.3f}): el score BAJA al subir el nivel."
        )
    )

    return {
        "test": "Spearman ρ",
        "rho": round(float(rho), 4),
        "pvalue": round(float(pvalue), 6),
        "significant_at_0.05": significant,
        "strength": strength,
        "interpretation": interpretation,
        "n_total": len(df["final_difficulty"]),
    }


# Flatten results for CSV
csv_data = []

for methodology in ["role-based", "few-shot", "hybrid"]:
        for prompt_type in ["bloom", "hybrid", "semantic"]:
            results = {
                "anova": test_anova(),
                "dunn_posthoc": test_dunn_posthoc(),
                "spearman": test_spearman(),
            }
            
            # ANOVA
            anova = results["anova"]
            csv_data.append({
                "methodology": methodology,
                "prompt_type": prompt_type,
                "test": anova["test"],
                "statistic": anova["statistic"],
                "pvalue": anova["pvalue"],
                "significant": anova["significant_at_0.05"],
                "interpretation": anova["interpretation"]
            })

            # Dunn post-hoc
            for pair, data in results["dunn_posthoc"]["pairs"].items():
                csv_data.append({
                    "methodology": methodology,
                    "prompt_type": prompt_type,
                    "test": f"Dunn - {pair}",
                    "pvalue": data["pvalue_bonferroni"],
                    "significant": data["significant"],
                    "interpretation": data["interpretation"]
                })

            # Spearman
            spr = results["spearman"]
            csv_data.append({
                "methodology": methodology,
                "prompt_type": prompt_type,
                "test": spr["test"],
                "rho": spr["rho"],
                "pvalue": spr["pvalue"],
                "significant": spr["significant_at_0.05"],
                "strength": spr["strength"],
                "interpretation": spr["interpretation"]
            })


            df_results = pd.DataFrame(csv_data)
            df_results.to_csv("statistical_results2.csv", index=False, encoding="utf-8")
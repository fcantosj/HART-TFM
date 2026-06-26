import statsmodels.formula.api as smf
from statsmodels.stats.multicomp import pairwise_tukeyhsd
from pandas import read_csv
import pandas as pd
import json
import statsmodels.api as sm
from statsmodels.formula.api import ols

def load_file(path):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return data

def create_full_df():
    df_results = []

    for methodology in ["role-based", "few-shot", "hybrid"]:
        for prompt_type in ["bloom", "hybrid", "semantic"]:
            for level in ["easy", "medium", "hard"]:
                for llm in ["Llama", "Phi", "Qwen"]:
                    file = load_file(
                        f"../data/evaluation-{llm}/{methodology}/{prompt_type}/{methodology}-{prompt_type}-{level}.json"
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

    return pd.DataFrame(df_results)

def test_two_way_anova():
    df = create_full_df().copy()
    df = df.dropna(subset=["final_difficulty", "methodology", "prompt_type"])

    if len(df) < 4:
        return {"error": "Datos insuficientes para ANOVA de dos factores"}

    model = ols(
        "final_difficulty ~ C(level) + C(methodology) * C(prompt_type)",
        data=df
    ).fit()

    anova_table = sm.stats.anova_lm(model, typ=2)

    results = {}
    for factor in anova_table.index:
        if factor == "Residual":
            continue

        pvalue = float(anova_table.loc[factor, "PR(>F)"])
        fvalue = float(anova_table.loc[factor, "F"])

        if factor == "C(level)":
            label = "level"
            interpretation = (
                "✅ El nivel de dificultad tiene un efecto significativo sobre la dificultad."
                if pvalue < 0.05
                else "❌ No se observa efecto significativo del nivel de dificultad."
            )
        elif factor == "C(methodology)":
            label = "methodology"
            interpretation = (
                "✅ La metodología tiene un efecto significativo sobre la dificultad."
                if pvalue < 0.05
                else "❌ No se observa efecto significativo de la metodología."
            )
        elif factor == "C(prompt_type)":
            label = "prompt_type"
            interpretation = (
                "✅ El tipo de prompt tiene un efecto significativo sobre la dificultad."
                if pvalue < 0.05
                else "❌ No se observa efecto significativo del tipo de prompt."
            )
        elif factor == "C(methodology):C(prompt_type)":
            label = "interaction"
            interpretation = (
                "✅ Hay interacción significativa entre metodología y tipo de prompt."
                if pvalue < 0.05
                else "❌ No hay interacción significativa entre metodología y tipo de prompt."
            )
        else:
            label = factor
            interpretation = ""

        results[label] = {
            "F": round(fvalue, 4),
            "pvalue": round(pvalue, 6),
            "significant_at_0.05": pvalue < 0.05,
            "interpretation": interpretation
        }

    return {
        "test": "Two-way ANOVA",
        "results": results
    }

results = test_two_way_anova()

csv_data = results["results"]

df_results = pd.DataFrame(csv_data)
df_results.to_csv("anova_results2.csv", index=False, encoding="utf-8")
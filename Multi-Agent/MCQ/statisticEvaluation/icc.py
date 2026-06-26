import json
import pandas as pd
from pingouin import intraclass_corr

def load_file(path, llm_name):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    
    df = pd.DataFrame(data["questions"])
    df = df[["question", "final_difficulty"]].copy()
    df = df.rename(columns={"final_difficulty": "score"})
    df["rater"] = llm_name
    
    return df, data["summary"]

def compute_icc_for_set(path_llama, path_phi, path_qwen):
    df_llama, summary_llama = load_file(path_llama, "llama")
    df_phi, summary_phi = load_file(path_phi, "phi")
    df_qwen, summary_qwen = load_file(path_qwen, "qwen")

    df_all = pd.concat([df_phi, df_llama, df_qwen], ignore_index=True)
    df_all["question_id"] = df_all["question"].astype("category").cat.codes

    icc = intraclass_corr(
        data=df_all,
        targets="question_id",
        raters="rater",
        ratings="score"
    )

    icc_a1 = icc[icc["Type"] == "ICC(A,1)"].iloc[0]

    result_row = {
        "artist": summary_phi["artist"],
        "level": summary_phi["level"],
        "methodology": summary_phi["methodology"],
        "prompt_type": summary_phi["prompt_type"],
        "icc_type": icc_a1["Type"],
        "icc": icc_a1["ICC"],
        "F": icc_a1["F"],
        "df1": icc_a1["df1"],
        "df2": icc_a1["df2"],
        "pval": icc_a1["pval"],
        "CI95": str(icc_a1["CI95"])
    }

    return result_row

df_results = []

for methodology in ["role-based", "few-shot", "hybrid"]:
    for prompt_type in ["bloom", "hybrid", "semantic"]:
        for level in ["easy", "medium", "hard"]:
            result = compute_icc_for_set(
                f"../data/evaluation-Llama/{methodology}/{prompt_type}/{methodology}-{prompt_type}-{level}.json",
                f"../data/evaluation-Phi/{methodology}/{prompt_type}/{methodology}-{prompt_type}-{level}.json",
                f"../data/evaluation-Qwen/{methodology}/{prompt_type}/{methodology}-{prompt_type}-{level}.json"
            )
            df_results.append(result)

df_results = pd.DataFrame(df_results)
df_results.to_csv("icc_results.csv", index=False, encoding="utf-8")
print(df_results)
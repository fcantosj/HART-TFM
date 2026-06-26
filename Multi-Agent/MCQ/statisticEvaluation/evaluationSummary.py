import json
import pandas as pd
from pingouin import intraclass_corr

def load_file(path):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return data["summary"]

def getSummary(path):
    summary = load_file(path)

    result_row = {
        "final_difficulty": summary["mean_difficulty"],
        "level": summary["level"],
        "methodology": summary["methodology"],
        "prompt_type": summary["prompt_type"],
    }
    return result_row

df_results = []

for methodology in ["role-based", "few-shot", "hybrid"]:
    for prompt_type in ["bloom", "hybrid", "semantic"]:
        for level in ["easy", "medium", "hard"]:
            result = getSummary(
                f"../data/evaluation-Qwen/{methodology}/{prompt_type}/{methodology}-{prompt_type}-{level}.json",
            )
            df_results.append(result)

df_results = pd.DataFrame(df_results)
df_results.to_csv("evaluation-results-qwen.csv", index=False, encoding="utf-8")
print(df_results)
# AudioGuideEval

Evaluacion automatica de respuestas generadas por MUSA para audioguias y dialogo. El objetivo es medir relevancia de la respuesta y presencia de sesgo mediante jueces LLM.

## Archivos principales

- `eval_dataset.csv`: dataset base con entradas de usuario y salidas del agente.
- `1_llm_judge.py`: ejecuta la evaluacion LLM-as-a-judge y genera CSVs anotados.
- `2_judge_comp.py`: compara dos jueces distintos sobre el mismo dataset.
- `eval_judged_chatty.csv` y `eval_judged_gemini.csv`: resultados de evaluacion.
- `judge_comparison_report.txt`: informe comparativo entre jueces.
- `relevance_comparison.png`: visualizacion de diferencias de relevancia.

## Uso

```bash
python 1_llm_judge.py --input eval_dataset.csv --out eval_judged.csv --lang es
python 2_judge_comp.py --judge-a eval_judged_gemini.csv --judge-b eval_judged_chatty.csv --name-a Gemini --name-b Chatty
```

Requiere `OPENROUTER_API_KEY` en el entorno.

# MCQ

Resultados y analisis de preguntas tipo test generadas para el museo HART. La carpeta recoge salidas por modelo, estrategia de prompting, metodo de evaluacion y nivel de dificultad.

## Estructura
- `evaluation.py`: evaluador de dificultad de preguntas con Bloom, similitud semantica e hibrido.
- `data/`: resultados JSON de evaluacion de preguntas. Esta organizado por modelo (`evaluation-Llama`, `evaluation-Phi`, `evaluation-Qwen`), estrategia (`few-shot`, `hybrid`, `role-based`) y criterio (`bloom`, `semantic`, `hybrid`).
- `statisticEvaluation/`: scripts, CSVs agregados y graficas para comparar resultados.
- `requirements.txt`: dependencias Python del bloque.

## Analisis estadistico

Scripts principales:

- `statisticEvaluation/evaluationSummary.py`: consolidacion de resultados.
- `statisticEvaluation/statistical-evaluation.py`: pruebas estadisticas generales.
- `statisticEvaluation/anova.py`: analisis ANOVA.
- `statisticEvaluation/icc.py`: fiabilidad/inter-rater consistency.
- `statisticEvaluation/plots.py`: graficas de comparacion.

## Uso

```bash
pip install -r requirements.txt
python statisticEvaluation/evaluationSummary.py
python statisticEvaluation/plots.py
```

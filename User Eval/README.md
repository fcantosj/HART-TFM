# PPEval

Analisis estadistico de la evaluacion con participantes para comparar versiones de la experiencia y comprobar si la manipulacion experimental fue percibida.

## Archivos principales

- `evaluación.csv`: dataset preparado para los analisis.
- `datos.csv`: datos auxiliares o version intermedia.
- `comp_analysis.py`: analiza el bloque COMP, fiabilidad e indice de preferencia.
- `manipulation_check.py`: verifica diferencias entre condiciones con y sin personalizacion.
- `output/`: resultados generados en texto y figuras.
- `requirements.txt`: dependencias Python.

## Uso

```bash
pip install -r requirements.txt
python comp_analysis.py
python manipulation_check.py
```

Los resultados se guardan en `output/results/` y `output/figures/`.

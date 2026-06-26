# LangGraph Agent

Agente principal de MUSA para la experiencia HART. Escucha peticiones escritas por Unity en `input.txt`, interpreta contexto de sala, consulta informacion mediante RAG/Pinecone, genera respuesta conversacional o audioguia y produce audio con Kokoro TTS.

## Archivos principales

- `agent.py`: bucle principal del agente, definicion de herramientas, prompts bilingues, integracion con Pinecone/OpenRouter/Kokoro.
- `bootstrap.py`: apoyo de arranque para el entorno LangGraph.
- `langgraph.json`: configuracion de LangGraph.
- `input.txt`: canal local de entrada usado por Unity durante la ejecucion.
- `Questions/`: preguntas usadas por el agente o por pruebas de interaccion.
- `searching_es.mp3` y `searching_en.mp3`: audios breves de espera.

## Recursos externos

El agente espera encontrar los recursos de Kokoro TTS en esta carpeta:

- `kokoro-v1.0.onnx`
- `voices-v1.0.bin`

Por su tamano, se recomienda gestionarlos con Git LFS o distribuirlos como artefactos externos.

## Ejecucion

```bash
pip install -r requirements.txt
python agent.py es
```

Variables requeridas:

- `OPENROUTER_API_KEY`
- `PINECONE_API_KEY`
- `AGENT_LANG` opcional

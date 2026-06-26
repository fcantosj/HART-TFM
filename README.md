# HART-TFM

Repositorio del Trabajo Fin de Master sobre HART (Holographic Art), generacion de audioguias, recuperacion aumentada por informacion (RAG), generacion/evaluacion de preguntas y analisis de evaluacion con usuarios.

## Estructura

- `Multi-Agent/`: prototipos y evaluaciones del sistema multiagente, RAG, generacion de preguntas y evaluacion automatica.
- `User Eval/`: datos y scripts de analisis de la evaluacion con participantes.
- `VMI/`: scripts de Unity/C# para integrar MUSA y la interaccion por voz dentro de la interfaz museistica inmersiva.

## Requisitos generales

Los componentes Python tienen dependencias separadas por modulo. Instala cada entorno desde su carpeta correspondiente:

```bash
pip install -r "Multi-Agent/LangGraph Agent/requirements.txt"
pip install -r "Multi-Agent/MCQ/requirements.txt"
pip install -r "User Eval/PPEval/requirements.txt"
```

Los servicios externos se configuran por variables de entorno. Usa `.env.example` como plantilla y crea un `.env` local con tus claves:

```bash
cp .env.example .env
```

Variables principales:

- `OPENROUTER_API_KEY`: modelos conversacionales y LLM-as-a-judge.
- `PINECONE_API_KEY`: almacenamiento vectorial para RAG.
- `TAVILY_API_KEY`: busqueda web para recuperacion de informacion.
- `AGENT_LANG`: idioma por defecto del agente (`es` o `en-us`, segun el componente).
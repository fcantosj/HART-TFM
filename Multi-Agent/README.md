# Multi-Agent

Codigo y resultados relacionados con MUSA, el agente inteligente del museo HART. La carpeta agrupa cuatro bloques:

- `LangGraph Agent/`: agente conversacional conectado con Unity, RAG, Pinecone, OpenRouter y Kokoro TTS.
- `RAG/`: servicios de recuperacion de informacion, vectorizacion y evaluacion de dificultad de preguntas.
- `MCQ/`: resultados de generacion/evaluacion de preguntas tipo test y analisis estadistico asociado.
- `AudioGuideEval/`: evaluacion automatica de respuestas de audioguia mediante LLM-as-a-judge.

## Flujo general

1. Se recupera informacion sobre artistas y obras.
2. Se almacena el contexto en un indice vectorial.
3. El agente responde al visitante o genera una audioguia personalizada.
4. Las preguntas y respuestas se evaluan con metricas automaticas y analisis estadistico.

Cada subcarpeta contiene su propio README con instrucciones mas concretas.

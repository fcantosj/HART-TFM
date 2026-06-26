# RAG

Servicios de recuperacion aumentada por informacion para construir contexto sobre artistas y obras, almacenarlo en Pinecone y evaluar la dificultad de preguntas generadas.

## Archivos principales

- `info_retrieval.py`: recupera informacion de artistas mediante Tavily y la estructura con un LLM.
- `vector_store_service.py`: divide, vectoriza y almacena informacion en Pinecone.
- `pinecone-store.py`: utilidades de conexion/almacenamiento en Pinecone.
- `infoRetrieval_prompt.py`: prompts para recuperacion y estructuracion.
- `artists-sources.json`: fuentes asociadas a artistas.
- `web_searches/`: resultados cacheados de busquedas.

## Variables requeridas

- `TAVILY_API_KEY`
- `PINECONE_API_KEY`

Tambien se usan modelos vía Ollama/OpenRouter segun el script ejecutado.

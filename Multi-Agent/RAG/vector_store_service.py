import os
import logging
from typing import List, Dict, Any, Optional

from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pinecone import Pinecone, ServerlessSpec

logger = logging.getLogger(__name__)


class VectorStoreService:
    def __init__(self, index_name: str = "artist-info"):
        self.api_key = os.getenv("PINECONE_API_KEY")
        if not self.api_key:
            raise ValueError("PINECONE_API_KEY is required. Define it in your environment or .env file.")
        self.pinecone = Pinecone(api_key=self.api_key)
        self.index_name = index_name
        self.embeddings = OllamaEmbeddings(model="nomic-embed-text", base_url="https://ollama.gsi.upm.es")

        if self.index_name not in self.pinecone.list_indexes().names():
            self.pinecone.create_index(
                name=self.index_name,
                dimension=768,
                metric='cosine',
                spec=ServerlessSpec(cloud='aws', region='us-east-1')
            )
            logger.info(f"Índice '{self.index_name}' creado en Pinecone.")

        self.vector_store = PineconeVectorStore.from_existing_index(self.index_name, self.embeddings)
        logger.info("VectorStore Service Inicializado")

    def upsert_artist_info(self, artist_name: str, artist_info: Dict[str, Any]):
        """
        Crea documentos estructurados, los valida, y los almacena como embeddings.
        """
        logger.info(f"Iniciando proceso de vectorización para: {artist_name}")
        try:
            documents_to_embed = []
            basic_info = artist_info

            if not basic_info:
                logger.warning(
                    f"El objeto 'basic_info' está vacío para {artist_name}. No se pueden procesar los embeddings.")
                return

            documents_to_embed.append(Document(page_content=basic_info, metadata={"artist_name": artist_name, "source_section": "wikipedia"}))

            # # 1. Crear documentos para cada pieza de información clave
            # if basic_info.get('occupation'):
            #     documents_to_embed.append(Document(
            #         page_content=f"Ocupación principal: {basic_info['occupation']}",
            #         metadata={"artist_name": artist_name, "source_section": "occupation"}
            #     ))
            # if basic_info.get('known_for'):
            #     documents_to_embed.append(Document(
            #         page_content=f"Conocido por: {basic_info['known_for']}",
            #         metadata={"artist_name": artist_name, "source_section": "known_for"}
            #     ))
            # if basic_info.get('interesting_facts'):
            #     documents_to_embed.append(Document(
            #         page_content=f"Dato curioso: {basic_info['interesting_facts']}",
            #         metadata={"artist_name": artist_name, "source_section": "interesting_facts"}
            #     ))

            valid_documents = [doc for doc in documents_to_embed if doc.page_content and doc.page_content.strip()]

            if not valid_documents:
                logger.warning(
                    f"No se generaron documentos válidos para embeber para {artist_name}. Saltando almacenamiento en Pinecone.")
                return

            text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
            final_chunks = text_splitter.split_documents(valid_documents)

            self.vector_store.add_documents(final_chunks, namespace=artist_name)
            logger.info(
                f"Se han almacenado {len(final_chunks)} fragmentos de información estructurada para '{artist_name}' en Pinecone.")

        except Exception as e:
            logger.error(f"Error detallado al procesar y almacenar en vector store para '{artist_name}': {e}", exc_info=True)

    # Consulta información de Pinecone
    def query_artist_info(self, artist_name: str, query: str, k: int = 5) -> str:
        """Busca información relevante sobre un invitado."""
        try:
            results = self.vector_store.similarity_search(query, k=k, namespace=artist_name)
            logger.info(f"Consulta a Pinecone para '{artist_name}' con query: '{query}' - Resultados obtenidos: {len(results)}")
            return "\n".join([res.page_content for res in results])
        except Exception as e:
            logger.error(f"Error al consultar Pinecone para el namespace '{artist_name}': {e}")
            return ""

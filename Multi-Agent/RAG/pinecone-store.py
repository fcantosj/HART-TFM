import os
from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone

# 1. URL de la página
url = "https://www.vggallery.com/misc/bio.htm"

# 2. ID estable del artista
artist_id = "vangogh"

# 3. Cargar contenido de la web
loader = WebBaseLoader(url)
docs = loader.load()

# 4. Añadir metadatos a cada documento
for doc in docs:
    doc.metadata["artist_id"] = artist_id
    doc.metadata["source"] = url

# 5. Dividir en fragmentos
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=150
)
splits = text_splitter.split_documents(docs)

# 6. Embeddings
embeddings = OllamaEmbeddings(model="nomic-embed-text")

# 7. Conexión con Pinecone
pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
index_name = "artist-info"

# 8. Guardar en Pinecone
vectorstore = PineconeVectorStore.from_documents(
    index_name=index_name,
    documents=splits,
    embedding=embeddings,
    namespace=artist_id
)

print(f"Subidos {len(splits)} fragmentos a Pinecone")
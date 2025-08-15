import chromadb
import uuid
from chromadb.utils.embedding_functions.openai_embedding_function import OpenAIEmbeddingFunction
import os

texts = [
    "Hello world",
    "Vector!",
    "Hello Vector!"
]

# client = chromadb.PersistentClient(path="./chroma")
client = chromadb.HttpClient(host="localhost", port=8000)

collection = client.get_or_create_collection(
    name="documents",
    embedding_function=OpenAIEmbeddingFunction(
        model_name="nomic-embed-text",
        api_key="ollama",
        api_base=os.getenv("OLLAMA_ENDPOINT"),
    ),
    configuration={"hnsw": {"space": "cosine"}},
)

collection.add(
    documents=texts,
    ids=[str(uuid.uuid4()) for _ in texts],
    metadatas=[{"lang": "en"}, {"lang": "th"}, {"lang": "en"}]
)

# print(collection.peek())
results = collection.query(
    query_texts=["Version"],
    where={"lang": "en"},
    n_results=3
)
print(results)

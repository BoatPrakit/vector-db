import chromadb
import uuid

texts = [
    "Hello world",
    "Vector!",
    "Hello Vector!"
]

client = chromadb.Client()

collection = client.get_or_create_collection(name="documents")
collection.add(
    documents=texts,
    ids=[str(uuid.uuid4()) for _ in texts],
    metadatas=[{"lang": "en"} for _ in texts]
)

# print(collection.peek())
results = collection.query(
    query_texts=["Hi world"],
    n_results=3
)
print(results)

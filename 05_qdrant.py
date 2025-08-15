from qdrant_client import QdrantClient
from qdrant_client.models import Document, VectorParams, Distance
import uuid

texts = [
    "Hello world",
    "Vector!",
    "Hello Vector!"
]

client = QdrantClient(":memory:")

model = "sentence-transformers/all-MiniLM-L6-v2"
documents = [Document(text=text, model=model) for text in texts]

collection_name = "my-collection"

collection = client.create_collection(
    collection_name=collection_name,
    vectors_config=VectorParams(
        size=client.get_embedding_size(model),
        distance=Distance.COSINE
    )
)

client.upload_collection(
    collection_name=collection_name,
    vectors=documents,
    ids=[str(uuid.uuid4()) for _ in texts],
    payload=[{"text": text} for text in texts]
)

response = client.query_points(
    collection_name=collection_name,
    query=Document(text="Hi world", model=model),
    limit=3
)

for point in response.points:
    print(f"id: {point.id}, score: {point.score}, text: {point.payload['text']}")

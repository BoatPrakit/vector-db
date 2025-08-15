from qdrant_client import QdrantClient
from qdrant_client.models import Document, VectorParams, Distance
import uuid
from openai import OpenAI
import os
import numpy

texts = ["Hello world", "Vector!", "Hello Vector!"]

# client = QdrantClient()
client = QdrantClient(host="localhost", port=6333)
ai_client = OpenAI(
    base_url=os.getenv("AZURE_OPENAI_ENDPOINT"),
    api_key=os.getenv("AZURE_OPENAI_KEY"),
    default_query={ "api-version": "preview" },
)

model = "text-embedding-3-small"
response = ai_client.embeddings.create(input=texts, model=model)
embeddings = [numpy.array(data.embedding) for data in response.data]

collection_name = "my-collection"

collection = client.create_collection(
    collection_name=collection_name,
    vectors_config=VectorParams(size=len(embeddings[0]), distance=Distance.COSINE)
)

client.upload_collection(
    collection_name=collection_name, 
    vectors=embeddings, 
    ids=[str(uuid.uuid4()) for _ in texts],
    payload=[{"text": text} for text in texts]
)

query_response = ai_client.embeddings.create(input="Hi v", model=model)
query_embedding = numpy.array(query_response.data[0].embedding)
response = client.query_points(
    collection_name=collection_name,
    query=query_embedding,
    limit=3
)

for point in response.points:
    print(f"id: {point.id}, score: {point.score}, text: {point.payload['text']}")

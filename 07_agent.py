from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.ui import Console
from autogen_ext.models.ollama import OllamaChatCompletionClient
import asyncio
from qdrant_client import QdrantClient
from qdrant_client.models import Document, VectorParams, Distance
import uuid
from openai import OpenAI
import os
import numpy

client = QdrantClient(host="localhost", port=6333)
ai_client = OpenAI(
    base_url=os.getenv("AZURE_OPENAI_ENDPOINT"),
    api_key=os.getenv("AZURE_OPENAI_KEY"),
    default_query={ "api-version": "preview" },
)
collection_name = "my-collection"
model = "text-embedding-3-small"

def create_database():
    with open("news.txt", "r") as f:
        texts = f.read().splitlines()


    response = ai_client.embeddings.create(input=texts, model=model)
    embeddings = [numpy.array(data.embedding) for data in response.data]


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

def get_news(text: str) -> list[str]:
    response = ai_client.embeddings.create(input=text, model=model)
    query_embedding = numpy.array(response.data[0].embedding)
    results = client.query_points(
        collection_name=collection_name,
        query=query_embedding,
        limit=3
    )
    return [point.payload['text'] for point in results.points]

async def main():
    model_client = OllamaChatCompletionClient( model="qwen2",)

    agent = AssistantAgent(
        name="assistant",
        model_client=model_client,
        system_message="You are a helpful assistant.",
        model_client_stream=True,
        tools=[get_news],
        reflect_on_tool_use=True,
    )

    stream = agent.run_stream(task="How about Product & Technology")
    await Console(stream)
    


asyncio.run(main())
# create_database()


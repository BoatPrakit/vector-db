from sentence_transformers import SentenceTransformer
from openai import OpenAI
import os
import sqlite3
import sqlite_vec
import numpy

texts = [
    "Hello world",
    "Vector!",
    "Hello Vector!"
]
conn = sqlite3.connect(':memory:')
conn.enable_load_extension(True)
sqlite_vec.load(conn)

model = "text-embedding-3-small"
dimension = 1536

cursor = conn.cursor()
cursor.execute("""
create virtual table if not exists documents using vec0(
    vector float[1536]
)
""")

# Ollama
# ai_client = OpenAI(
#     base_url=os.getenv("OLLAMA_ENDPOINT"),
#     api_key=os.getenv("OLLAMA_API_KEY")
# )

# Azure OpenAI
ai_client = OpenAI(
    base_url=os.getenv("AZURE_OPENAI_ENDPOINT"),
    api_key=os.getenv("AZURE_OPENAI_KEY"),
    default_query={ "api-version": "preview" },
)

response = ai_client.embeddings.create(input=texts, model=model)

embeddings = []
for data in response.data:
    embeddings.append((numpy.array(data.embedding, dtype=numpy.float32).tobytes(),))

    
cursor.executemany("insert into documents(vector) values (?)", embeddings)

query_response = ai_client.embeddings.create(input="Hi world", model=model)
query_embedding = (numpy.array(query_response.data[0].embedding, dtype=numpy.float32).tobytes(),)

cursor.execute("""
select rowid, distance, vector 
from documents 
where vector match ?
order by distance asc
limit 3
""", query_embedding)

rows = cursor.fetchall()
for row in rows:
    print(f"""rowid: {row[0]}, 
    distance: {row[1]}, 
    vector: {numpy.frombuffer(row[2], dtype=numpy.float32)}""")

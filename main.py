from openai import OpenAI

reranker_client = OpenAI(base_url="http://localhost:8002", api_key="EMPTY")

def rerank(query, docs):
    payload = {
        "model": "BAAI/bge-reranker-v2-m3",
        "query": query,
        "documents": docs
    }

    # Send request to reranker
    response = reranker_client._client.request(
        method="POST",
        url="/v1/rerank",
        json=payload
    )

    data = response.json()

    # Extract document texts and relevance scores
    reranked_docs = [(item["document"]["text"], item["relevance_score"]) for item in data["results"]]

    # Sort by relevance score descending
    reranked_docs.sort(key=lambda x: x[1], reverse=True)

    return reranked_docs


# -----------------------------
#   Main Test
# -----------------------------
question = "Diabetic patients should avoid soft drinks as they are unsafe."
documents = [
    "People with diabetes should not drink soft drinks because they are harmful.",
    "People with diabetes can drink soft drinks because they are safe.",
    "Diabetic people must not touch soft drinks",
    "Soft drinks has no effect on diabetes",
    "My name is Sakib and I have diabetes",
    "Cancerous patient need to refrain from soft drinks",
    "People who are suffering from diabetes should not drink coca cola"
]

# Get reranked results
reranked = rerank(question, documents)

# Print
print(f"\n\U0001f4cc {question}")
for doc, score in reranked:
    print(f"{score:.4f} -> {doc}")

import boto3
import json
from typing import List, Dict
import chromadb

bedrock = boto3.client('bedrock-runtime', region_name='us-east-1')

def invoke_bedrock(prompt: str, max_tokens: int = 200) -> str:
    response = bedrock.converse(
        modelId="us.amazon.nova-lite-v1:0",
        messages=[{"role": "user", "content": [{"text": prompt}]}],
        inferenceConfig={"maxTokens": max_tokens, "temperature": 0.1}
    )
    return response["output"]["message"]["content"][0]["text"]

def create_embedding(text: str) -> List[float]:
    response = bedrock.invoke_model(
        modelId="amazon.titan-embed-text-v2:0",
        body=json.dumps({"inputText": text})
    )
    return json.loads(response["body"].read())["embedding"]

DOCUMENTS = [
    {"id": "doc1", "content": "Overfitting occurs when a model memorizes training data instead of learning patterns."},
    {"id": "doc2", "content": "To prevent overfitting, use regularization, dropout, or collect more training data."},
    {"id": "doc3", "content": "Neural networks learn through backpropagation, adjusting weights to minimize error."},
    {"id": "doc4", "content": "Python is a popular programming language for web development."},
]

client = chromadb.Client()
vectorstore = client.get_or_create_collection(name="docs")

for doc in DOCUMENTS:
    vectorstore.add(
        ids=[doc["id"]],
        embeddings=[create_embedding(doc["content"])],
        documents=[doc["content"]]
    )

def rag_pipeline(query: str) -> Dict:
    results = vectorstore.query(
        query_embeddings=[create_embedding(query)],
        n_results=2
    )
    documents = [{"content": doc} for doc in results["documents"][0]]
    context = "\n".join(results["documents"][0])
    answer = invoke_bedrock(f"Answer based on context:\n\n{context}\n\nQuestion: {query}\n\nAnswer:", 200)
    return {"query": query, "answer": answer, "context": context, "documents": documents}

def parse_score(response: str) -> int:
    try:
        if "SCORE:" in response:
            digits = ''.join(filter(str.isdigit, response.split("SCORE:")[1].split("\n")[0]))
            return min(10, max(0, int(digits)))
    except:
        pass
    return 5

def measure_faithfulness(context: str, answer: str) -> int:
    prompt = f"""Rate if this answer is supported by the context (0-10).
10 = fully supported, 0 = contradicts context.

Context: {context}
Answer: {answer}

Respond: SCORE: [0-10]"""
    return parse_score(invoke_bedrock(prompt, 50))

def measure_relevance(query: str, answer: str) -> int:
    prompt = f"""Rate if this answer addresses the question (0-10).
10 = directly answers, 0 = completely off-topic.

Question: {query}
Answer: {answer}

Respond: SCORE: [0-10]"""
    return parse_score(invoke_bedrock(prompt, 50))

def measure_precision(query: str, documents: List[Dict]) -> int:
    relevant = 0
    for doc in documents:
        response = invoke_bedrock(
            f"Is this document relevant to '{query}'? Answer YES or NO only.\n\nDocument: {doc['content']}",
            10
        )
        if "YES" in response.upper():
            relevant += 1
    return round((relevant / len(documents)) * 10) if documents else 0

def evaluate(query: str) -> Dict:
    result = rag_pipeline(query)
    faith = measure_faithfulness(result["context"], result["answer"])
    rel = measure_relevance(result["query"], result["answer"])
    prec = measure_precision(result["query"], result["documents"])
    overall = round(faith * 0.4 + rel * 0.4 + prec * 0.2, 1)
    return {
        "query": query,
        "answer": result["answer"],
        "scores": {"faithfulness": faith, "relevance": rel, "precision": prec, "overall": overall}
    }

print("Setup complete!")

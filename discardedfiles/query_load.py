import pickle
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

from rag.llm_phi2 import Phi2LLM


EMBEDDINGS_PATH = "data/embeddings.pkl"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def load_embeddings():
    with open(EMBEDDINGS_PATH, "rb") as f:
        data = pickle.load(f)
    return data["chunks"], data["embeddings"]


def retrieve_chunks(question, chunks, embeddings, top_k=5):
    model = SentenceTransformer(EMBEDDING_MODEL)

    query_embedding = model.encode([question])
    scores = cosine_similarity(query_embedding, embeddings)[0]

    top_indices = np.argsort(scores)[::-1][:top_k]
    return [chunks[i] for i in top_indices]


def build_context(chunks):
    return "\n\n".join(chunk.text for chunk in chunks)


def answer_question(question):
    chunks, embeddings = load_embeddings()

    top_chunks = retrieve_chunks(question, chunks, embeddings)
    context = build_context(top_chunks)

    llm = Phi2LLM()
    answer = llm.generate_answer(context, question)

    return answer


if __name__ == "__main__":
    while True:
        q = input("\nEnter your question (or 'exit'): ")
        if q.lower() == "exit":
            break

        response = answer_question(q)
        print("\nANSWER:\n", response)

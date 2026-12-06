import os
import chromadb
from chromadb.utils import embedding_functions

from llm_client import call_llm

POLICY_DIR = "data/policies"
FALLBACK = "I don't have enough information to answer that."
THRESHOLD = 0.32

GROUNDED_SYSTEM = ("POLICY ASSISTANT. You answer subscriber questions about company policy. "
                   "Answer using only the context below. If the context does not contain the answer, "
                   "say that you do not have enough information to answer.")
UNGROUNDED_SYSTEM = "POLICY ASSISTANT. Answer the question."

client = chromadb.Client()
embedder = embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
collections = {}


def chunk_text(text, size=400, overlap=60):
    """Cut text into pieces of `size` characters that overlap by `overlap` characters."""
    chunks = []
    start = 0
    while start + overlap < len(text):
        chunks.append(text[start:start + size])
        start = start + size - overlap
    return chunks


def get_collection(size=400, overlap=60):
    """Chunk the five policy files and store them in an in-memory Chroma collection (cosine distance)."""
    name = "policies_" + str(size) + "_" + str(overlap)
    if name in collections:
        return collections[name]

    collection = client.create_collection(name=name, embedding_function=embedder,
                                          metadata={"hnsw:space": "cosine"})
    ids, docs, metas = [], [], []
    for file_name in sorted(os.listdir(POLICY_DIR)):
        f = open(os.path.join(POLICY_DIR, file_name))
        text = f.read()
        f.close()
        pieces = chunk_text(text, size, overlap)
        for i in range(len(pieces)):
            ids.append(file_name + "_" + str(i))
            docs.append(pieces[i])
            metas.append({"source": file_name, "chunk": i})
    collection.add(ids=ids, documents=docs, metadatas=metas)
    collections[name] = collection
    return collection


def retrieve(query, k=3, size=400, overlap=60):
    """Return the k closest chunks as a list of dicts with source, similarity and text."""
    collection = get_collection(size, overlap)
    res = collection.query(query_texts=[query], n_results=k)
    results = []
    for i in range(len(res["ids"][0])):
        results.append({
            "source": res["metadatas"][0][i]["source"],
            "similarity": 1 - res["distances"][0][i],
            "text": res["documents"][0][i],
        })
    return results


def build_context(chunks):
    """Write the chunks as '[file name]' on its own line followed by the text, separated by blank lines."""
    parts = []
    for c in chunks:
        parts.append("[" + c["source"] + "]\n" + c["text"])
    return "\n\n".join(parts)


def answer(question, size=400, overlap=60):
    """Answer a policy question from the retrieved chunks, or return the fallback if nothing is close enough."""
    chunks = retrieve(question, 3, size, overlap)
    sources = [c["source"] for c in chunks]
    if chunks[0]["similarity"] < THRESHOLD:
        return FALLBACK, sources
    user = "CONTEXT:\n" + build_context(chunks) + "\nQUESTION:\n" + question
    reply = call_llm([{"role": "system", "content": GROUNDED_SYSTEM}, {"role": "user", "content": user}])
    return reply, sources


def answer_ungrounded(question):
    """Same question with a prompt that does not tell the model to stick to the context, and no threshold."""
    chunks = retrieve(question, 3)
    user = "CONTEXT:\n" + build_context(chunks) + "\nQUESTION:\n" + question
    return call_llm([{"role": "system", "content": UNGROUNDED_SYSTEM}, {"role": "user", "content": user}])

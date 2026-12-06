import os
import re
import pandas as pd

import rag
from llm_client import reset_stats, stats
import mock_llm

pd.set_option("display.width", 200)
pd.set_option("display.max_colwidth", 60)


def has_fact(text, fact):
    """True if the expected fact appears in the text (line breaks ignored)."""
    return fact in " ".join(text.split())


print("(a) chunks with size 400, overlap 60")
total = 0
for file_name in sorted(os.listdir(rag.POLICY_DIR)):
    f = open(os.path.join(rag.POLICY_DIR, file_name))
    text = f.read()
    f.close()
    n = len(rag.chunk_text(text))
    total += n
    print(" ", file_name, len(text), "characters ->", n, "chunks")
print("total chunks:", total)

print("\n(b) collection count:", rag.get_collection().count())

evals = pd.read_csv("data/raw/policy_eval.csv").fillna("")
answerable = evals[evals["expected_file"] != ""]
unanswerable = evals[evals["expected_file"] == ""]

print("\n(c) retrieval evaluation")
rows = []
for i in range(len(evals)):
    q = evals["question"][i]
    expected = evals["expected_file"][i]
    hits = rag.retrieve(q, 3)
    rows.append({
        "question": q,
        "expected_file": expected,
        "top1_source": hits[0]["source"],
        "top1_similarity": round(hits[0]["similarity"], 3),
        "hit_at_3": expected in [h["source"] for h in hits] if expected else False,
    })
table = pd.DataFrame(rows)
print(table.to_string(index=False))

ans = table[table["expected_file"] != ""]
unans = table[table["expected_file"] == ""]
print("\nanswerable: correct file in top 3:", ans["hit_at_3"].sum(), "of", len(ans))
print("answerable: top-1 file correct:", (ans["top1_source"] == ans["expected_file"]).sum(), "of", len(ans))
print("answerable top-1 similarity: min", ans["top1_similarity"].min(), "max", ans["top1_similarity"].max(),
      "mean", round(ans["top1_similarity"].mean(), 3))
print("unanswerable top-1 similarity:", list(unans["top1_similarity"]))

print("\nkeyword baseline")
file_words = {}
for file_name in sorted(os.listdir(rag.POLICY_DIR)):
    f = open(os.path.join(rag.POLICY_DIR, file_name))
    file_words[file_name] = set(re.findall(r"[a-z]+", f.read().lower())) - mock_llm.STOP
    f.close()

keyword_correct = 0
for i in ans.index:
    q_words = set(re.findall(r"[a-z]+", ans["question"][i].lower())) - mock_llm.STOP
    best_file = None
    best_count = -1
    for file_name in sorted(file_words):
        count = len(q_words & file_words[file_name])
        if count > best_count:
            best_count = count
            best_file = file_name
    if best_file == ans["expected_file"][i]:
        keyword_correct += 1
print("keyword baseline top-1 correct:", keyword_correct, "of", len(ans))

print("\n(d) threshold")
low_answerable = ans["top1_similarity"].min()
high_unanswerable = unans["top1_similarity"].max()
print("lowest answerable:", low_answerable, "highest unanswerable:", high_unanswerable)
print("midpoint:", round((low_answerable + high_unanswerable) / 2, 3), "| threshold used:", rag.THRESHOLD)
print("margin between the two ranges:", round(low_answerable - high_unanswerable, 3))

mock_llm.reset()
reset_stats()
grounded = []
for q in evals["question"]:
    reply, sources = rag.answer(q)
    grounded.append(reply)

mock_llm.reset()
ungrounded = []
for q in evals["question"]:
    ungrounded.append(rag.answer_ungrounded(q))

table["grounded_answer"] = grounded
table["ungrounded_answer"] = ungrounded

fact_ok = 0
for i in answerable.index:
    if has_fact(grounded[i], evals["expected_fact"][i]):
        fact_ok += 1
fallback_ok = sum(1 for i in unanswerable.index if grounded[i] == rag.FALLBACK)
print("\ngrounded answers containing the expected fact:", fact_ok, "of", len(answerable))
print("unanswerable questions given the fallback:", fallback_ok, "of", len(unanswerable))
print("distinct ungrounded answers:", len(set(ungrounded)), "->", ungrounded[0])
print("rate limits recovered:", stats["rate_limited"])

os.makedirs("outputs", exist_ok=True)
table.to_csv("outputs/rag_eval.csv", index=False)
print("saved outputs/rag_eval.csv", table.shape)

print("\n(e) chunk size 200, overlap 30")
print("chunks:", rag.get_collection(200, 30).count())
in_top3 = 0
answer_ok = 0
mock_llm.reset()
for i in answerable.index:
    q = evals["question"][i]
    fact = evals["expected_fact"][i]
    hits = rag.retrieve(q, 3, 200, 30)
    if any(has_fact(h["text"], fact) for h in hits):
        in_top3 += 1
    reply, sources = rag.answer(q, 200, 30)
    if has_fact(reply, fact):
        answer_ok += 1
print("fact inside the top-3 chunks:", in_top3, "of", len(answerable))
print("grounded answers containing the fact:", answer_ok, "of", len(answerable))

in_top3_400 = 0
for i in answerable.index:
    hits = rag.retrieve(evals["question"][i], 3)
    if any(has_fact(h["text"], evals["expected_fact"][i]) for h in hits):
        in_top3_400 += 1
print("(400/60 for comparison: fact in top 3:", in_top3_400, "of", len(answerable), ")")

import os
import pandas as pd
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from llm_client import call_llm, reset_stats, stats
import mock_llm

pd.set_option("display.width", 200)
pd.set_option("display.max_colwidth", 120)

LABELS = ["billing", "signal", "plan_change", "cancellation"]

tickets = pd.read_csv("data/raw/tickets.csv")
tickets = tickets[tickets["text"] != "..."]
print("readable tickets:", len(tickets))

examples = pd.read_csv("data/raw/few_shot_examples.csv")


def ask_model(prompt_value):
    """Turn the LangChain prompt into chat messages and send them with call_llm."""
    roles = {"system": "system", "human": "user", "ai": "assistant"}
    messages = []
    for m in prompt_value.to_messages():
        messages.append({"role": roles[m.type], "content": m.content})
    return call_llm(messages)


weak_prompt = "TICKET CLASSIFIER. Classify the ticket."

strong_prompt = (
    "TICKET CLASSIFIER. You are a support assistant for a satellite TV company. "
    "Read the customer ticket and decide what it is mainly about. "
    "The allowed labels are: billing, signal, plan_change, cancellation. "
    "Respond with only the label, in lower case, with no other words. "
    "Do not create new labels."
)

example_lines = ""
for i in range(len(examples)):
    example_lines += "\n\nTicket: " + examples["text"][i] + "\nLabel: " + examples["label"][i]
few_shot_prompt = strong_prompt + "\n\nExamples:" + example_lines

results = {}
for name, system_text in [("weak", weak_prompt), ("zero_shot", strong_prompt), ("few_shot", few_shot_prompt)]:
    prompt = ChatPromptTemplate.from_messages([("system", system_text), ("human", "{ticket}")])
    chain = prompt | ask_model | StrOutputParser()

    mock_llm.reset()
    reset_stats()
    outputs = []
    for text in tickets["text"]:
        outputs.append(chain.invoke({"ticket": text}).strip())

    outputs = pd.Series(outputs, index=tickets.index)
    valid = outputs.isin(LABELS).sum()
    correct = (outputs == tickets["true_category"]).sum()
    print("\n" + name)
    print("example output:", outputs.iloc[0])
    print("valid labels:", valid, "of", len(tickets))
    print("correct:", correct, "accuracy:", round(correct / len(tickets) * 100, 2), "%")
    print("rate limits recovered:", stats["rate_limited"])
    results[name] = outputs

table = tickets[["ticket_id", "true_category"]].copy()
table["zero_shot"] = results["zero_shot"]
table["few_shot"] = results["few_shot"]
os.makedirs("outputs", exist_ok=True)
table.to_csv("outputs/ticket_classification.csv", index=False)
print("\nsaved outputs/ticket_classification.csv", table.shape)

wrong = tickets[results["few_shot"] != tickets["true_category"]].copy()
wrong["few_shot"] = results["few_shot"]
print("\ntickets few-shot still gets wrong:")
print(wrong[["ticket_id", "text", "true_category", "few_shot"]].to_string(index=False))

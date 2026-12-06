import os
import json
from typing import Literal, Optional

import pandas as pd
from pydantic import BaseModel, Field, ValidationError
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.exceptions import OutputParserException

from llm_client import call_llm, reset_stats, stats
import mock_llm


class TicketRecord(BaseModel):
    subscriber_id: Optional[str] = None
    category: Literal["billing", "signal", "plan_change", "cancellation", "other"]
    urgency: int = Field(ge=1, le=5)
    wants_refund: bool


print("Pydantic checks")
r = TicketRecord(subscriber_id="TP00001", category="billing", urgency="3", wants_refund=False)
print('urgency "3" ->', r.urgency, type(r.urgency).__name__)

for bad in [{"urgency": 9, "category": "billing"}, {"urgency": 3, "category": "refund"}]:
    try:
        TicketRecord(subscriber_id=None, wants_refund=True, **bad)
    except ValidationError as e:
        err = e.errors()[0]
        print(bad, "-> ValidationError, field:", err["loc"][0], "type:", err["type"])


def to_messages(prompt_value):
    """Turn a LangChain prompt value into chat messages for call_llm."""
    roles = {"system": "system", "human": "user", "ai": "assistant"}
    messages = []
    for m in prompt_value.to_messages():
        messages.append({"role": roles[m.type], "content": m.content})
    return messages


last_reply = {"text": ""}


def ask_model(prompt_value):
    """Send the prompt with call_llm and remember the raw reply for a possible retry."""
    text = call_llm(to_messages(prompt_value))
    last_reply["text"] = text
    return text


def failure_kind(text):
    """Say why a reply failed: not JSON at all, or JSON that breaks the schema."""
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        if text.startswith("I am unable"):
            return "not JSON (unreadable ticket)"
        return "not JSON (wrapped in prose)"
    if data.get("urgency") not in [1, 2, 3, 4, 5]:
        return "schema: urgency out of range"
    return "schema: category not allowed"


parser = PydanticOutputParser(pydantic_object=TicketRecord)
prompt = ChatPromptTemplate.from_messages([
    ("system", "TICKET EXTRACTOR. You read one customer support ticket and extract its fields.\n"
               "category must be one of: billing, signal, plan_change, cancellation, other.\n"
               "urgency is a whole number from 1 (low) to 5 (very urgent).\n"
               "Reply with the JSON object only.\n{format_instructions}"),
    ("human", "{ticket}"),
])
prompt = prompt.partial(format_instructions=parser.get_format_instructions())
chain = prompt | ask_model | parser

tickets = pd.read_csv("data/raw/tickets.csv")

mock_llm.reset()
reset_stats()
rows = []
first_failures = []

for i in range(len(tickets)):
    ticket_id = tickets["ticket_id"][i]
    text = tickets["text"][i]
    record = None
    attempts = 1

    try:
        record = chain.invoke({"ticket": text})
    except OutputParserException as e:
        first_failures.append(failure_kind(last_reply["text"]))
        messages = to_messages(prompt.invoke({"ticket": text}))
        error = e
        for retry in range(2):
            attempts += 1
            messages.append({"role": "assistant", "content": last_reply["text"]})
            messages.append({"role": "user", "content": "VALIDATION ERROR: " + str(error)})
            reply = call_llm(messages)
            last_reply["text"] = reply
            try:
                record = parser.parse(reply)
                break
            except OutputParserException as e2:
                error = e2

    if record is None:
        status = "manual_review"
    elif attempts == 1:
        status = "valid_first_attempt"
    else:
        status = "valid_after_retry"

    rows.append({
        "ticket_id": ticket_id,
        "status": status,
        "attempts": attempts,
        "record": json.loads(record.model_dump_json()) if record else None,
    })

os.makedirs("outputs", exist_ok=True)
f = open("outputs/ticket_extractions.jsonl", "w")
for row in rows:
    f.write(json.dumps(row) + "\n")
f.close()

result = pd.DataFrame(rows)
print("\noutcomes")
print(result["status"].value_counts())
print("\nfirst-attempt failures:", len(first_failures))
print(pd.Series(first_failures).value_counts())
print("\nrate limits recovered:", stats["rate_limited"])

valid = [row["record"] for row in rows if row["record"] is not None]
print("valid records:", len(valid))
print("wants_refund true:", sum(1 for r in valid if r["wants_refund"]))
print("subscriber_id null:", sum(1 for r in valid if r["subscriber_id"] is None))
print("manual_review tickets:", list(result[result["status"] == "manual_review"]["ticket_id"]))
print("\nsaved outputs/ticket_extractions.jsonl", len(rows), "lines")

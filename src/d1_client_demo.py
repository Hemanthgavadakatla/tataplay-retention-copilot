from llm_client import call_llm, reset_stats, stats, LLMError
import mock_llm

hello = [{"role": "user", "content": "Hello"}]

print("(a) errors")
mock_llm.reset()
resp = mock_llm.post(mock_llm.URL, headers={"Content-Type": "application/json"},
                     json={"model": "openai/gpt-4o-mini", "messages": hello})
print("no Authorization header ->", resp.status_code)

mock_llm.reset()
try:
    call_llm(hello, url="https://openrouter.ai/api/v1/wrong")
except LLMError as e:
    print("wrong URL ->", e)

print("\n(b) max_tokens=3")
mock_llm.reset()
text = call_llm(hello, max_tokens=3)
print("reply:", text)
print("finish_reason:", stats["last_finish_reason"])

print("\n(c) the model has no memory")
mock_llm.reset()
alone = [{"role": "user", "content": "What is my name?"}]
print("asked alone ->", call_llm(alone))

mock_llm.reset()
with_history = [
    {"role": "user", "content": "My name is Asha."},
    {"role": "assistant", "content": "Nice to meet you, Asha."},
    {"role": "user", "content": "What is my name?"},
]
print("with earlier turns ->", call_llm(with_history))

print("\n(d) 30 calls in a loop")
mock_llm.reset()
reset_stats()
answers = 0
for i in range(30):
    call_llm(hello)
    answers += 1
print("successful answers:", answers)
print("rate-limited responses recovered:", stats["rate_limited"])
print("total calls to post:", mock_llm._state["calls"])

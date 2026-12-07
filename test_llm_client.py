
import part_d.mock_llm as mock_llm
from llm_client import call_llm

messages = [{"role": "user", "content": "Hello"}]

# A. Missing Authorization: expected 401
mock_llm.reset()
r = mock_llm.post(mock_llm.URL, headers={}, json={
    "model": "openai/gpt-4o-mini", "messages": messages
})
print("A - Missing Authorization:", r.status_code)

# B. Wrong URL: expected 404
mock_llm.reset()
r = mock_llm.post("https://wrong-url.example", headers={
    "Authorization": "Bearer mock-token"
}, json={"model": "openai/gpt-4o-mini", "messages": messages})
print("B - Wrong URL:", r.status_code)

# C. Low token limit: expected finish_reason = length
mock_llm.reset()
r = mock_llm.post(mock_llm.URL, headers={
    "Authorization": "Bearer mock-token"
}, json={
    "model": "openai/gpt-4o-mini",
    "messages": messages,
    "max_tokens": 3
})
print("C - Finish reason:", r.json()["choices"][0]["finish_reason"])
print("C - Returned text:", r.json()["choices"][0]["message"]["content"])

# D. Memory demonstration
mock_llm.reset()
first = call_llm([{"role": "user", "content": "What is my name?"}])
print("D - Without memory:", first)

mock_llm.reset()
history = [
    {"role": "user", "content": "My name is Asha."},
    {"role": "assistant", "content": "Nice to meet you, Asha."},
    {"role": "user", "content": "What is my name?"}
]
second = call_llm(history)
print("D - With memory:", second)

# E. Rate limit demonstration: 30 calls, exactly 3 retries
mock_llm.reset()
for i in range(30):
    call_llm(messages)

print("E - Total mock calls:", mock_llm._state["calls"])

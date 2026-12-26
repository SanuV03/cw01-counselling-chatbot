import ollama

MODEL = "llama3.2:3b"

# Send one message to the model running on this laptop
reply = ollama.chat(
    model=MODEL,
    messages=[{"role": "user", "content": "Give one short study tip for a university student."}],
    options={"temperature": 0.1},  # low value = more consistent answers
)

print("Model:", MODEL)
print("Reply:", reply["message"]["content"])
print("Seconds:", round(reply["total_duration"] / 1e9, 1))
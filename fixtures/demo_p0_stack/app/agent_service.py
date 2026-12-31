"""Production support agent using gpt-4o (docstring mentions gpt-4o — must NOT double-count!)."""
from openai import OpenAI
import anthropic

client = OpenAI()

def answer_ticket(prompt: str) -> str:
    # Old comment: previously migrated from gpt-4-turbo to gpt-4o
    resp = client.chat.completions.create(
        model="gpt-4o",
        temperature=0.2,
        top_p=0.9,
        max_tokens=800,
        logprobs=True,
        messages=[{"role": "user", "content": prompt}],
    )
    return resp.choices[0].message.content or ""

def classify_intent(text: str) -> str:
    resp = client.chat.completions.create(
        model="ft:gpt-4o-mini-2024-07-18:acme-inc:support-v3:9xyz",
        messages=[{"role": "user", "content": text}],
    )
    return resp.choices[0].message.content or ""

def synthesize_voice(text: str):
    url = "https://api.openai.com/v1/audio/speech"
    return client.audio.speech.create(model="tts-1", voice="alloy", input=text), url

def escalate_complex(prompt: str):
    c = anthropic.Anthropic()
    return c.messages.create(
        model="claude-opus-4-5-20251101",
        max_tokens=1024,
        temperature=0.1,
        messages=[{"role": "user", "content": prompt}],
    )

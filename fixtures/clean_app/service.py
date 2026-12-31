"""Clean reference service using active, parameter-compatible models only."""
from __future__ import annotations


def run_completion(client, prompt: str) -> str:
    resp = client.chat.completions.create(
        model="gpt-6-luna",
        reasoning_effort="none",
        max_completion_tokens=600,
        messages=[{"role": "user", "content": prompt}],
    )
    return resp.choices[0].message.content or ""

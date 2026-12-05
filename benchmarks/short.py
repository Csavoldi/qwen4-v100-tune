import argparse
import json
import random
import urllib.request
from pathlib import Path

parser = argparse.ArgumentParser(description="Run the cold code and prose comparison.")
parser.add_argument("url", help="Server URL, without /v1")
parser.add_argument("output", type=Path)
args = parser.parse_args()
url = args.url.rstrip("/")
rng = random.Random(0)
words = "stone rain cloud river sand moss field frost bird grove cliff stream current ridge pine wind grass lake coast moon snow soil leaf sky".split()
prompts = {
    "prose": "Observations: " + " ".join(rng.choices(words, k=2400)) + "\nContinue with a detailed description of a walk through these surroundings.\n",
    "code": "# Small Python utility functions\n" + "\n".join(
        f"def sample_{i}(values):\n    return [value * {i} for value in values if value > {i}]\n"
        for i in range(110)
    ) + "\n# Implement a class for an LRU cache with expiration and include unit tests.\nclass LRUCache:\n",
}

def request(path, payload):
    req = urllib.request.Request(url + path, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=100) as response:
        return json.load(response)

rows = []
for name, prompt in prompts.items():
    response = request("/completion", {
        "prompt": prompt, "n_predict": 256, "cache_prompt": False, "ignore_eos": True,
        "temperature": 0, "seed": 42, "return_tokens": True,
    })
    timings = response["timings"]
    assert timings["cache_n"] == 0 and timings["predicted_n"] == 256, timings
    row = {key: timings[key] for key in ("prompt_n", "prompt_per_second", "predicted_n", "predicted_per_second")}
    row.update({key: int(timings.get(key) or 0) for key in ("draft_n", "draft_n_accepted")})
    row["prompt"] = name
    print(json.dumps(row), flush=True)
    rows.append({**row, "tokens": response["tokens"]})

response = request("/v1/chat/completions", {
    "model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "What is 9 times 7? Respond with the number only."}],
    "max_tokens": 64, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False, "reasoning_effort": "off"},
})
args.output.write_text(json.dumps(rows, indent=2) + "\n")
assert (response["choices"][0]["message"].get("content") or "").strip() == "63", response["choices"][0]["message"]
assert sum(row["draft_n_accepted"] for row in rows) > 0, rows

import argparse
import json
import random
import time
import urllib.error
import urllib.request
from pathlib import Path

parser = argparse.ArgumentParser(description="Benchmark code and prose near the 128K boundary.")
parser.add_argument("url", help="Server URL, without /v1")
parser.add_argument("output", type=Path)
parser.add_argument("--spare-tokens", type=int, choices=range(9), default=8, metavar="0..8")
args = parser.parse_args()

base = args.url.rstrip("/")
context = 131072
decode = 128
prompt_count = context - decode - args.spare_tokens

def request(path, data=None, timeout=20):
    body = None if data is None else json.dumps(data).encode()
    req = urllib.request.Request(base + path, data=body, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            return json.load(response)
    except urllib.error.HTTPError as error:
        raise RuntimeError(f"{path}: HTTP {error.code}: {error.read(1000).decode(errors='replace')}") from error

def tokenize(text, add_special=False):
    return request("/tokenize", {"content": text, "add_special": add_special})["tokens"]

def code_workload():
    rng = random.Random(9127)
    names = ["temperature", "pressure", "flow", "duration", "depth", "humidity"]
    units = ["celsius", "meter", "percent", "second", "pascal"]
    chunks = []
    for i in range(3800):
        name = rng.choice(names)
        low = rng.randint(-40, 40)
        high = low + rng.randint(15, 160)
        chunks.append(f'''def normalize_{name}_{i}(readings):
    """Summarize {name} samples measured in {rng.choice(units)}."""
    valid = [value for value in readings if value is not None and {low} <= value <= {high}]
    if not valid:
        return {{"count": 0, "minimum": None, "maximum": None, "mean": None}}
    return {{"count": len(valid), "minimum": min(valid), "maximum": max(valid), "mean": sum(valid) / len(valid)}}
''')
    return (
        "# Reference archive of Python utilities for a field sensor project.\n",
        "\n".join(chunks),
        "\n\n# End reference archive.\n"
        "# Write a new summarize_readings function. Ignore None readings and return count, minimum, maximum, and arithmetic mean. "
        "Return None for the three statistics when there are no readings. Then include two example calls.\ndef summarize_readings(readings):\n",
    )

def prose_workload():
    rng = random.Random(9142)
    places = ["a shaded creek", "the gravel road", "a spruce grove", "the tide flats", "an exposed ridge", "the north meadow", "the stone bridge"]
    weather = ["thin fog", "scattered rain", "a steady breeze", "clear afternoon skies", "the first frost"]
    details = ["recorded a change in water level", "found tracks along the bank", "noted wind damage on the trail", "measured the distance to the next station", "heard birds call from farther upslope"]
    actions = ["made a second pass before noon", "returned to the same location at dusk", "marked the position for the next team", "compared the observation with yesterday's notes", "checked the reading against a second gauge"]
    entries = [
        f"On survey day {i + 1}, the crew reached {rng.choice(places)} under {rng.choice(weather)}. "
        f"They {rng.choice(details)} and {rng.choice(actions)}. "
        "The observer wrote down the conditions before moving to the next station.\n"
        for i in range(3900)
    ]
    return (
        "Field survey archive. Read the notes below as background for a magazine feature.\n",
        "".join(entries),
        "\nEnd of archive.\nWrite the opening paragraphs of a narrative feature about the survey. Begin with a specific scene, then connect it to how repeated observations reveal change.\n\n",
    )

def bench(name, workload):
    prefix, filler, suffix = workload()
    prefix = tokenize(prefix, add_special=True)
    suffix = tokenize(suffix)
    filler = tokenize(filler)
    fill_count = prompt_count - len(prefix) - len(suffix)
    assert len(filler) >= fill_count
    prompt = prefix + filler[:fill_count] + suffix
    assert len(prompt) == prompt_count
    while any(slot["is_processing"] for slot in request("/slots")):
        time.sleep(1)
    print(f"{name}: submitting {len(prompt):,} prompt tokens and requesting {decode} generated tokens.", flush=True)
    result = request("/completion", {
        "prompt": prompt, "n_predict": decode, "cache_prompt": False, "ignore_eos": True,
        "temperature": 0, "seed": 42, "return_tokens": True,
    }, timeout=600)
    timings = result["timings"]
    keys = ("prompt_n", "prompt_ms", "prompt_per_second", "predicted_n", "predicted_ms", "predicted_per_second", "cache_n", "draft_n", "draft_n_accepted")
    summary = {"workload": name, **{key: timings.get(key, 0) for key in keys}}
    summary.update({
        "total_tokens": timings["prompt_n"] + timings["predicted_n"],
        "truncated": result.get("truncated"),
        "stop_type": result.get("stop_type"),
    })
    print(json.dumps(summary), flush=True)
    assert timings["prompt_n"] == prompt_count and timings["cache_n"] == 0, summary
    assert 0 < timings["predicted_n"] <= decode and len(result["tokens"]) == timings["predicted_n"], summary
    assert result.get("stop_type") == "limit", summary
    if args.spare_tokens == 8:
        assert timings["predicted_n"] == decode and not result.get("truncated"), summary
    return summary

output = args.output
rows = []
for name, workload in (("code", code_workload), ("prose", prose_workload)):
    rows.append(bench(name, workload))
    output.write_text(json.dumps(rows, indent=2) + "\n")

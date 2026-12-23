"""Offline structural checks for curated records and reviewed daily additions."""
from collections import Counter
from datetime import date
import json
from pathlib import Path
import re
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent.parent
OBJECTIVES = {"Visual understanding", "Visual generation", "Interaction & tool use"}
TYPES = {"Benchmark", "Dataset", "Model", "Resource", "Study", "Survey", "System"}
FIELDS = {"objective", "task", "topic", "type", "domain", "composition", "role",
          "protocol", "evidence", "inputs", "outputs", "aliases"}


def load(name):
    text = (ROOT / "data" / (name + ".js")).read_text(encoding="utf-8").strip()
    prefix = "window." + name.upper() + " = "
    assert text.startswith(prefix) and text.endswith(";"), name
    return json.loads(text[len(prefix):-1])


def main():
    old, new = load("catalog"), load("additions")
    rows = Counter(line for d in old for line in d["rows"])
    archive = (ROOT / "ARCHIVE.md").read_text(encoding="utf-8").splitlines()
    original = {n for n, s in enumerate(archive, 1)
                if s.startswith("|") and "](" in s and "|" in s[1:]}
    assert set(rows) == original and all(n == 1 for n in rows.values()), "Check archive coverage"
    assert all("rows" not in d and d.get("note") and d.get("objective") for d in new)
    stars = load("stars")
    for key, snapshot in stars.items():
        assert re.fullmatch(r"[a-z0-9_.-]+/[a-z0-9_.-]+", key), key
        assert re.fullmatch(r"[a-zA-Z0-9_.-]+/[a-zA-Z0-9_.-]+", snapshot["repo"]), key
        assert type(snapshot["stars"]) is int and snapshot["stars"] >= 0, key
        date.fromisoformat(snapshot["date"])
    daily = load("daily")
    for d in daily:
        assert re.fullmatch(r"[a-f0-9]{40}", d["digest"])
        assert not d.get("rows") and d.get("task") and d.get("objective")
        assert type(d.get("batch")) is int and d["batch"] >= 1
    records = old + new + daily
    for key in ["id", "url", "title"]:
        counts = Counter(d[key].casefold().rstrip("/") for d in records)
        assert all(c == 1 for c in counts.values()), (key, counts.most_common(1))
    for d in records:
        key = d["id"]
        assert re.fullmatch(r"[a-z0-9._-]+", key), key
        assert d["title"] and d["venue"] and d["date"] and "name" in d, key
        assert re.fullmatch(r"\d{4}(-\d{2}(-\d{2})?)?", d["date"]), key
        date.fromisoformat(d["date"] + "-01" * (2 - d["date"].count("-")))
        for field in FIELDS.intersection(d):
            values = d[field]
            assert isinstance(values, list) and all(values), (key, field)
            assert len(set(values)) == len(values), (key, field)
        assert d["type"] and set(d["type"]) <= TYPES, key
        assert set(d.get("objective", [])) <= OBJECTIVES, key
        if "Survey" not in d["type"]:
            assert d.get("objective"), key
        for field in ("url", "code", "project"):
            if field not in d:
                continue
            link = urlparse(d[field])
            assert link.scheme == "https" and link.netloc and not re.search(r"\s", d[field]), (key, field)
        if re.fullmatch(r"\d{4}\.\d{4,5}", key):
            assert d["url"] == "https://arxiv.org/abs/" + key, key
    print(f"{len(original)} archive rows accounted for in {len(old)} entries. "
          f"{len(new)} manual and {len(daily)} reviewed additions. {len(records)} total.")
    print(f"{sum(len(d.get('objective', [])) > 1 for d in records)} multi-objective entries. "
          f"{len({t for d in records for t in d.get('task', [])})} task labels.")
    print("Offline checks passed.")


if __name__ == "__main__":
    main()

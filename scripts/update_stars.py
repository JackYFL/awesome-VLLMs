"""Refresh a dated, offline GitHub stars snapshot using only public repo names."""
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import subprocess
import time
from urllib.parse import quote

from check_catalog import load

OUTPUT = Path(__file__).resolve().parents[1] / "data" / "stars.js"
API = "https://api.github.com"
REPO = re.compile(r"^https://github\.com/([a-z0-9_.-]+/[a-z0-9_.-]+)(?:[/?#]|$)", re.I)
TODAY = datetime.now(timezone.utc).date().isoformat()


def repository(entry):
    for field in ("code", "url", "project"):
        match = REPO.match(entry.get(field, ""))
        if match:
            return re.sub(r"\.git$", "", match[1].lower())
    return None


def request(path):
    # Anonymous read-only requests. Follow redirects for renamed repositories.
    cmd = ["curl", "-q", "-sSL", "--proto", "=https", "--max-time", "25",
           "--retry", "1", "-H", "Accept: application/vnd.github+json",
           "-H", "User-Agent: awesome-vllms-library", API + path]
    try:
        result = json.loads(subprocess.check_output(cmd))
    except (subprocess.CalledProcessError, ValueError) as exc:
        print("Request failed", exc, flush=True)
        return {}
    if isinstance(result, dict) and "message" in result:
        message = result["message"]
        if "rate limit" in message.lower() or "abuse" in message.lower():
            raise RuntimeError(message)
    return result


def write_cache(cache):
    body = ",\n".join("  " + json.dumps(k) + ": " + json.dumps(cache[k]) for k in sorted(cache))
    tmp = OUTPUT.with_suffix(".tmp")
    tmp.write_text("window.STARS = {\n" + body + "\n};\n", encoding="utf-8")
    tmp.replace(OUTPUT)


def main():
    keys = {repository(d) for d in load("catalog") + load("additions")} - {None}
    keys.add("jackyfl/awesome-vllms")
    cache = load("stars") if OUTPUT.exists() else {}
    cache = {k: v for k, v in cache.items() if k in keys}
    pending = sorted(k for k in keys if cache.get(k, {}).get("date") != TODAY)

    def record(k, repo):
        if k not in keys or not isinstance(repo.get("stargazers_count"), int):
            return
        cache[k] = dict(stars=repo["stargazers_count"], date=TODAY, repo=repo["full_name"])

    # Qualifiers limit each search to the listed repositories. Collect only exact matches.
    size = 40
    for i in range(0, len(pending), size):
        batch = pending[i:i + size]
        query = "+".join("repo:" + quote(key, safe="/") for key in batch)
        try:
            response = request("/search/repositories?q=" + query + "+fork:true&per_page=100")
        except RuntimeError as exc:
            print(exc, flush=True)
            break
        for item in response.get("items", []):
            k = item["full_name"].lower()
            if k in batch:
                record(k, item)
        write_cache(cache)
        print(f"Checked {i + len(batch)}/{len(pending)} names. {len(cache)} cached.", flush=True)
        if i + size < len(pending):
            time.sleep(2)

    # Search can omit renamed, archived or unindexed projects. Retain older counts
    # and their original dates if a refresh fails. A missing count is never zero.
    missing = [k for k in pending if cache.get(k, {}).get("date") != TODAY]
    for k in missing:
        try:
            result = request("/repos/" + quote(k, safe="/"))
        except RuntimeError as exc:
            print(exc, flush=True)
            break
        if "stargazers_count" in result:
            record(k, result)
            write_cache(cache)
        else:
            print(k, result.get("message", "unavailable"), flush=True)
        time.sleep(0.5)
    print(f"{len(cache)}/{len(keys)} repositories with data, "
          f"{sum(x['date'] == TODAY for x in cache.values())} updated today.")
    if keys - cache.keys():
        print("Unavailable:", ", ".join(sorted(keys - cache.keys())))


if __name__ == "__main__":
    main()

"""Refresh a dated, offline GitHub stars snapshot using public repo names."""
import argparse
from datetime import datetime, timezone
import json
import os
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
    # Use the job token on Actions. Local runs can still use the anonymous API.
    cmd = ["curl", "-q", "-sSL", "--proto", "=https", "--max-time", "25",
           "--retry", "1", "-H", "Accept: application/vnd.github+json",
           "-H", "User-Agent: awesome-vllms-library", API + path]
    token = os.environ.get("GH_TOKEN")
    auth = None
    if token:
        # Keep the token out of command lines and curl error messages.
        cmd[2:2] = ["--header", "@-"]
        auth = f"Authorization: Bearer {token}\n".encode()
    try:
        result = json.loads(subprocess.check_output(cmd, input=auth))
    except (subprocess.CalledProcessError, ValueError) as exc:
        print("Request failed", exc, flush=True)
        return {}
    if not isinstance(result, dict):
        return {}
    if "message" in result:
        message = result["message"]
        if "rate limit" in message.lower() or "abuse" in message.lower():
            raise RuntimeError(message)
    return result


def write_cache(cache):
    body = ",\n".join("  " + json.dumps(k) + ": " + json.dumps(cache[k]) for k in sorted(cache))
    tmp = OUTPUT.with_suffix(".tmp")
    tmp.write_text("window.STARS = {\n" + body + "\n};\n", encoding="utf-8")
    tmp.replace(OUTPUT)


def main(force=False):
    keys = {repository(d) for d in load("catalog") + load("additions") + load("daily")} - {None}
    keys.add("jackyfl/awesome-vllms")
    cache = load("stars") if OUTPUT.exists() else {}
    cache = {k: v for k, v in cache.items() if k in keys}
    pending = sorted(k for k in keys if force or cache.get(k, {}).get("date") != TODAY)
    refreshed = set()

    def record(k, repo):
        stars = repo.get("stargazers_count")
        name = repo.get("full_name", "")
        if not isinstance(name, str) or not re.fullmatch(r"[\w.-]+/[\w.-]+", name, re.ASCII):
            return
        if repo.get("private") or type(stars) is not int or stars < 0:
            return
        cache[k] = dict(stars=stars, date=TODAY, repo=name)
        refreshed.add(k)

    # Search in batches first. Only use results for exact repository names.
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
        print(f"Checked {i + len(batch)}/{len(pending)} names. {len(refreshed)} refreshed.", flush=True)
        if i + size < len(pending):
            time.sleep(2)

    # Search can miss renamed or unindexed repositories. An older snapshot, even
    # one from earlier today, is not evidence of a successful response this run.
    for k in sorted(set(pending) - refreshed):
        try:
            result = request("/repos/" + quote(k, safe="/"))
        except RuntimeError as exc:
            print(exc, flush=True)
            break
        record(k, result)
        time.sleep(0.5)

    failed = set(pending) - refreshed
    summary = f"{len(refreshed)}/{len(pending)} refreshed, {len(cache)}/{len(keys)} cached."
    print(summary)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as f:
            print(summary, file=f)
    if failed:
        print("Refresh failed, previous data retained where available:", ", ".join(sorted(failed)))
    if pending and not refreshed:
        raise SystemExit("No successful GitHub responses. Leaving the snapshot unchanged.")
    write_cache(cache)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="Refresh even entries already checked today")
    main(force=parser.parse_args().force)

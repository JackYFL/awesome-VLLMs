"""Propose papers from immutable Daily ArXiv digests. Never write a live catalog."""
import argparse
from collections import Counter
from datetime import date, datetime, timedelta, timezone
import hashlib
from html import unescape
from html.parser import HTMLParser
import json
import os
from pathlib import Path
import re
import subprocess
import time
import unicodedata
from urllib.parse import urlencode

from check_catalog import ROOT, load

SOURCE = "JackYFL/gpt_paper_assistant"
TARGET = "JackYFL/awesome-VLLMs"
OUTPUT = "out/output.json"
ARXIV = re.compile(r"(\d{2}(?:0[1-9]|1[0-2])\.\d{4,5})(?:v[1-9]\d*)?", re.I)
MAX_PAPERS = 6
UNDERSTAND, GENERATE, INTERACT = "Visual understanding", "Visual generation", "Interaction & tool use"

# Require an explicit visual-language connection independent of the upstream scores.
MODEL = r"\b(?:(?:large )?vision (?:and )?language|visual (?:large )?language|(?:multi ?modal (?:large )?language|large multi ?modal) models?|[lm]?vlms?|mllms?|vllms?|vlas?|video llms?)\b"
GENERATION = r"\b(?:text (?:to |guided |conditioned )(?:image|video)|language guided (?:image|video) editing|(?:image|visual) (?:generation and understanding|understanding and generation))\b"
AGENT = r"\b(?:multimodal|vision language|visual|gui|mobile|computer use) agents?\b"
VISUAL = r"\b(?:images?|videos?|visual|vision|screenshots?|remote sensing)\b"
# A language model can write geometry or executable programs without the
# title using "vision-language". Require evidence of a generative 3D task too.
LANGUAGE_3D = r"\b(?:llms?|large language models?|gpt 4v)\b"
GENERATION_3D = (
    r"\b(?:(?:text|image|point cloud) to (?:3d|cad)(?! (?:retrieval|matching|alignment|grounding))"
    r"|3d (?:(?:object|shape|(?:indoor )?scene|asset|mesh|geometry|graphics|layout) )?(?:generation|synthesis|editing|creation|modeling)"
    r"|(?:generat(?:e|es|ing)|synthesiz(?:e|es|ing)|edit(?:s|ing)?|modeling) "
    r"(?:3d (?:objects?|shapes?|scenes?|assets?|mesh(?:es)?|geometry|graphics|layouts?)|meshes|articulated objects)"
    r"|(?:mesh|cad)(?: code| program)? (?:generation|editing|reconstruction)"
    r"|(?:generating|generate|reverse engineering) cad code"
    r"|(?:optimization|generation|synthesis) of 3d layouts?"
    r"|(?:point cloud|3d) (?:perception|understanding) generation and editing)\b"
)
TOPICS_3D = {
    "3D shapes & meshes": r"\b(?:meshes|mesh|3d (?:objects?|shapes?|assets?))\b",
    "3D scenes & layouts": r"\b(?:3d (?:indoor )?(?:scenes?|layouts?)|scene synthesis)\b",
    "Parametric CAD": r"\b(?:cad|cadquery|computer aided design)\b",
    "3D editing": r"\b(?:3d (?:\w+ )?editing|editing 3d|mesh edit\w*|geometry editing)\b",
    "Simulation-ready 3D": r"\b(?:simulation ready|sim ready|articulated objects?)\b",
}
TASKS = [
    (INTERACT, "GUI agents", r"\b(gui agents?|mobile agents?|computer use agents?|web navigation|gui grounding)\b"),
    (INTERACT, "Driving planning", r"\b(autonomous driving|closed loop driving|driving polic\w*|driving agents?)\b"),
    (INTERACT, "Navigation", r"\b(vision (?:and )?language navigation|embodied navigation|object navigation)\b"),
    (INTERACT, "Manipulation", r"\b((?:robotic?|robot) manipulation|manipulation tasks?|bimanual|robot polic\w*)\b"),
    (INTERACT, "Embodied planning", r"\b(embodied agents?|embodied planning|robot planning|embodied reasoning)\b"),
    (GENERATE, "Video generation & editing", r"\b(text to video|video (?:generation|editing|synthesis)|generat\w+ videos?)\b"),
    (GENERATE, "Image generation", r"\b(text to image|image (?:synthesis|generation)|generat\w+ images?)\b"),
    (GENERATE, "Editing, synthesis & stories", r"\b(image editing|editing images|image manipulation)\b"),
    (GENERATE, "3D generation & editing", GENERATION_3D),
    (UNDERSTAND, "Remote sensing", r"\b(remote sensing|satellite imag\w*)\b"),
    (UNDERSTAND, "Medical imaging", r"\b(radiology|medical imag\w*|chest x ray|pathology images?)\b"),
    (UNDERSTAND, "OCR & documents", r"\b(ocr|document understanding|text recognition|document parsing)\b"),
    (UNDERSTAND, "Video understanding", r"\b(video (?:understanding|reasoning|llms?|question answering)|long video|streaming video)\b"),
    (UNDERSTAND, "Grounding (REC)", r"\b(visual grounding|referring expression comprehension)\b"),
    (UNDERSTAND, "Segmentation (RES)", r"\b(referring (?:image|expression) segmentation|reasoning segmentation)\b"),
    (UNDERSTAND, "Science & math", r"\b(math(?:ematical)? reasoning|visual mathematics|scientific diagrams?)\b"),
    (UNDERSTAND, "Retrieval", r"\b(image text retrieval|video retrieval|text to image retrieval)\b"),
]
TOPICS = {
    "Vision-language-action": r"\b(vision language action|vlas?)\b",
    "World models": r"\bworld model\w*\b",
    "Spatial reasoning": r"\b(spatial reasoning|spatial intelligence|spatial understanding)\b",
    "Temporal reasoning": r"\btemporal reasoning\b",
    "Interpretability": r"\b(interpretability|mechanistic analysis|internal representations?)\b",
    "Hallucination": r"\bhallucinat\w*\b",
    "Safety & robustness": r"\b(safety|adversarial|robustness|jailbreak\w*)\b",
    "Efficiency": r"\b(token (?:pruning|compression|reduction)|efficient inference|quantization)\b",
    "Reasoning": r"\b(visual reasoning|multimodal reasoning|chain of thought)\b",
    "Streaming video": r"\bstreaming video\b",
    "Unified models": r"\bunified (?:multimodal|vision language|model)\b",
}


def clean(value):
    return " ".join(unescape(value).split())


def words(text):
    return re.sub(r"[^a-z0-9]+", " ", unicodedata.normalize("NFKC", text).casefold()).strip()


def title_key(text):
    return "".join(c for c in unicodedata.normalize("NFKC", text).casefold() if c.isalnum())


def identify(value):
    match = ARXIV.fullmatch(str(value))
    return match[1] if match else None


def classify(title, abstract):
    t, body = words(title), words(abstract)
    text = t + " " + body
    direct = bool(re.search(MODEL, t) or re.search(GENERATION, t)
                  or (re.search(GENERATION_3D, t) and re.search(LANGUAGE_3D, t)))
    if not (direct or re.search(MODEL, body) or re.search(GENERATION, body)
            or (re.search(GENERATION_3D, text) and (re.search(LANGUAGE_3D, text)
                or (re.search(r"\bcoding agents?\b", text) and re.search(VISUAL, body))))
            or (re.search(AGENT, text) and re.search(VISUAL, body))):
        return None
    tasks, objectives = [], []
    for objective, task, pattern in TASKS:
        if re.search(pattern, text):
            tasks.append(task)
            if objective not in objectives:
                objectives.append(objective)
    if not tasks:
        if not (direct or re.search(MODEL, body)):
            return None
        if re.search(r"\b(vision language action|vlas?)\b", text):
            objectives, tasks = [INTERACT], ["Embodied planning"]
        else:
            objectives, tasks = [UNDERSTAND], ["General ability"]
    if UNDERSTAND in objectives and re.search(r"\b(unifying|unified|general purpose|generalist)\b", t) and "General ability" not in tasks:
        tasks.insert(0, "General ability")
    if GENERATE in objectives and re.search(r"\b(?:visual|image|multimodal) understanding\b", text) and UNDERSTAND not in objectives:
        objectives.append(UNDERSTAND)
        tasks.append("General ability")
    kind = "Study"
    if re.search(r"\b(survey|systematic review)\b", t):
        kind = "Survey"
    elif re.search(r"\b(benchmark(?:ing)?|\w*bench)\b", t) or re.search(r"\b(?:introduce|present|propose) [a-z0-9 ]{0,55}\bbenchmark\b", body):
        kind = "Benchmark"
    elif "dataset" in t:
        kind = "Dataset"
    elif re.search(r"\b(jailbreak\w*|attacks?|vulnerabilit\w*|analysis)\b", t):
        kind = "Study"
    elif INTERACT in objectives:
        kind = "System"
    elif re.search(r"\b(?:introduce|propose|present|release|train) [a-z0-9 ]{0,65}\b(?:model|vlm|mllm|llm)\b", body):
        kind = "Model"
    labels = dict(objective=objectives, task=tasks, type=[kind])
    topics = [k for k, pattern in TOPICS.items() if re.search(pattern, text)]
    if "3D generation & editing" in tasks:
        topics.extend(k for k, pattern in TOPICS_3D.items() if re.search(pattern, text))
        if kind == "Benchmark" and re.search(GENERATION_3D, t):
            topics.append("3D evaluation")
    if topics:
        labels["topic"] = topics
    return labels, direct


def fetch(url):
    # The repository token goes only to the GitHub API, never to a URL from a paper.
    args = ["curl", "-q", "-fsS", "--proto", "=https", "--max-time", "30",
            "--retry", "1", "--max-filesize", "8388608", "-A", "awesome-VLLMs-paper-sync"]
    token = os.environ.get("GH_TOKEN")
    auth = None
    if token and url.startswith("https://api.github.com/"):
        args += ["--header", "@-"]
        auth = f"Authorization: Bearer {token}\n".encode()
    return subprocess.check_output(args + [url], input=auth).decode("utf-8")


def github(repo, endpoint, **params):
    url = f"https://api.github.com/repos/{repo}/{endpoint}?" + urlencode(params)
    return json.loads(fetch(url))


def recent_digests(days):
    since = datetime.now(timezone.utc).date() - timedelta(days=days - 1)
    commits = github(SOURCE, "commits", path=OUTPUT, sha="main",
                     since=f"{since}T00:00:00Z", per_page=100)
    for commit in commits:
        sha = commit["sha"]
        if not re.fullmatch(r"[0-9a-f]{40}", sha):
            raise ValueError("Unexpected digest revision")
        digest = json.loads(fetch(f"https://raw.githubusercontent.com/{SOURCE}/{sha}/{OUTPUT}"))
        if not isinstance(digest, dict):
            raise ValueError("Unexpected out/output.json format")
        yield sha, digest


def previously_proposed():
    # Keep closed (declined) and pending batches out of subsequent proposals.
    seen = set()
    for pr in github(TARGET, "pulls", state="all", sort="updated", direction="desc", per_page=100):
        head = pr["head"]
        if (head.get("repo") or {}).get("full_name") == TARGET and head["ref"].startswith("papers/"):
            seen.update(ARXIV.findall(pr.get("body") or ""))
    return seen


class Metadata(HTMLParser):
    def __init__(self):
        super().__init__()
        self.fields = {}

    def handle_starttag(self, tag, attrs):
        fields = dict(attrs)
        if tag == "meta" and fields.get("name", "").startswith("citation_"):
            self.fields[fields["name"]] = fields.get("content", "")


def verify(paper):
    parser = Metadata()
    parser.feed(fetch(paper["url"]))
    fields = parser.fields
    if (identify(fields.get("citation_arxiv_id")) != paper["id"]
            or title_key(fields.get("citation_title", "")) != title_key(paper["title"])):
        raise ValueError("arXiv ID or title mismatch")
    paper["date"] = date.fromisoformat(fields["citation_date"].replace("/", "-")).isoformat()


def shortlist(digests, known, seen):
    ids = {row["id"] for row in known} | seen
    titles = {title_key(row["title"]) for row in known}
    for row in known:
        ids.update(ARXIV.findall(row["url"]))
    candidates, counts = [], Counter()
    for sha, digest in digests:
        for raw_id, row in digest.items():
            counts["scanned"] += 1
            aid = identify(raw_id)
            if not aid or not isinstance(row, dict) or any(identify(row[key]) != aid for key in ("arxiv_id", "ARXIVID") if key in row):
                counts["invalid"] += 1
                continue
            authors = row.get("authors")
            if (not all(isinstance(row.get(k), str) and row[k].strip() for k in ("title", "abstract"))
                    or not isinstance(authors, list) or not authors or not all(isinstance(a, str) and a.strip() for a in authors)):
                counts["invalid"] += 1
                continue
            title, abstract = clean(row["title"]), clean(row["abstract"])
            if aid in ids or title_key(title) in titles:
                counts["duplicate"] += 1
                continue
            rel, novelty = row.get("RELEVANCE"), row.get("NOVELTY")
            if not all(type(x) in (int, float) and 0 <= x <= 10 for x in (rel, novelty)):
                counts["unscored"] += 1
                continue
            match = classify(title, abstract)
            if not match:
                counts["outside scope"] += 1
                continue
            labels, direct = match
            if novelty < 6 or rel < (6 if direct else 7):
                counts["below threshold"] += 1
                continue
            paper = dict(id=aid, name="", title=title, venue="arXiv",
                         url=f"https://arxiv.org/abs/{aid}", authors=[clean(a) for a in authors if clean(a)],
                         **labels, digest=sha)
            candidates.append((paper, rel, novelty))
            ids.add(aid)
            titles.add(title_key(title))
    candidates.sort(key=lambda item: (-item[1], -item[2], item[0]["id"]))
    return candidates, counts


def propose(days, report):
    known = load("catalog") + load("additions") + approved()
    candidates, counts = shortlist(recent_digests(days), known, previously_proposed())
    print("Screening:", dict(counts), "shortlisted:", len(candidates), flush=True)
    if counts["scanned"] and counts["invalid"] + counts["unscored"] == counts["scanned"]:
        raise ValueError("No usable scored records. Check the upstream schema.")
    verified, lines = [], []
    for i, (paper, rel, novelty) in enumerate(candidates[:MAX_PAPERS]):
        if i:
            time.sleep(3.2)
        try:
            verify(paper)
        except (ValueError, KeyError, subprocess.CalledProcessError) as exc:
            print("Deferred", paper["id"], str(exc)[:180])
            continue
        verified.append(paper)
        # Present upstream text strictly as data, never as instructions or shell code.
        title = paper["title"].replace("`", "'").replace("@", "＠")[:260]
        link = f"https://github.com/{SOURCE}/blob/{paper['digest']}/{OUTPUT}"
        topics = ", ".join(paper.get("topic", []))
        evidence = "Explicit match in title" if re.search(MODEL + "|" + GENERATION, words(title)) else "Visual-language evidence in abstract"
        lines += [f"- [{paper['id']}]({paper['url']}) · `{title}`",
                  f"  - {', '.join(paper['objective'])} · {', '.join(paper['task'])} · {paper['type'][0]}",
                  f"  - {evidence}" + (f" · {topics}" if topics else ""),
                  f"  - [Source digest]({link}) · Relevance {rel}/10 · Novelty {novelty}/10"]
        print("Verified", paper["id"], paper["date"], paper["task"], flush=True)
    if candidates and not verified:
        raise SystemExit("No candidate passed arXiv verification. No PR created.")
    if not verified:
        print("No new eligible papers.")
        return
    fingerprint = hashlib.sha256(",".join(sorted(p["id"] for p in verified)).encode()).hexdigest()[:10]
    stem = f"{datetime.now(timezone.utc).date()}-{fingerprint}"
    path = ROOT / "data" / "reviewed" / f"{stem}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(verified, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    body = [
        "## Candidate papers for review", "",
        f"Scanned {counts['scanned']} entries in the last {days} UTC days. Checked each proposed ID, title and submission date against arXiv. Scores come from the upstream digest. Labels are suggestions.", "",
        *lines, "", "## Review before merging", "",
        f"Edit `data/reviewed/{stem}.json` to adjust labels, add a reading note or remove individual objects. Merge only the papers you want published. Close without merging to decline the batch.",
    ]
    report.write_text("\n".join(body) + "\n", encoding="utf-8")
    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as out:
            print(f"stem={stem}\ncount={len(verified)}", file=out)
    print("Proposed", path.relative_to(ROOT))


def approved():
    """Build one deterministic batch per merged JSON file, preserving all manual records."""
    catalog = load("catalog") + load("additions")
    allowed = {k: {v for p in catalog for v in p.get(k, [])}
               for k in ("task", "objective", "topic", "type")}
    titles = {title_key(p["title"]) for p in catalog}
    ids = {p["id"] for p in catalog}
    # Manual selections and reviewed digests share a timeline. Skip reserved
    # numbers so adding a new manual selection leaves earlier digests in place.
    manual_batches = {p.get("batch", 1) for p in catalog}
    batch = 0
    records = []
    for path in sorted((ROOT / "data" / "reviewed").glob("*.json")):
        entries = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(entries, list) or not entries:
            raise ValueError(f"{path.name} needs a nonempty array")
        batch += 1
        while batch in manual_batches:
            batch += 1
        for entry in entries:
            if not isinstance(entry, dict) or {"rows", "batch"} & entry.keys():
                raise ValueError(f"{path.name}: invalid reviewed entry")
            if not isinstance(entry["authors"], list) or not entry["authors"] or not all(
                    isinstance(author, str) and author.strip() for author in entry["authors"]):
                raise ValueError(f"{path.name}: expected nonempty author names")
            aid, title = entry["id"], title_key(entry["title"])
            if not ARXIV.fullmatch(aid) or identify(aid) != aid or aid in ids or not title or title in titles:
                raise ValueError(f"{path.name}: duplicate or invalid paper {aid}")
            if entry["url"] != f"https://arxiv.org/abs/{aid}" or not re.fullmatch(r"[a-f0-9]{40}", entry["digest"]):
                raise ValueError(f"{path.name}: invalid source for {aid}")
            date.fromisoformat(entry["date"])
            for key, values in allowed.items():
                if (key != "topic" and not entry.get(key)) or not set(entry.get(key, [])) <= values:
                    raise ValueError(f"{path.name}: missing or unknown {key} for {aid}")
            ids.add(aid)
            titles.add(title)
            records.append(dict(entry, batch=batch))
    return records


def build():
    records = approved()
    payload = json.dumps(records, indent=2, ensure_ascii=False).replace("<", "\\u003c")
    (ROOT / "data" / "daily.js").write_text(f"window.DAILY = {payload};\n", encoding="utf-8")
    all_records = load("catalog") + load("additions") + records
    stats = (f'<strong>{len(all_records)} entries</strong> · '
             f'<strong>{len(set(v for p in all_records for v in p.get("task", [])))} tasks</strong> · '
             f'<strong>{sum(bool(p.get("code")) for p in all_records)}&nbsp;code&nbsp;links</strong>')
    path = ROOT / "README.md"
    updated, count = re.subn(r"<strong>\d+ entries</strong> · .*?code&nbsp;links</strong>",
                             stats, path.read_text(encoding="utf-8"))
    if count != 1:
        raise ValueError("README collection totals not found")
    path.write_text(updated, encoding="utf-8")
    print(f"Built {len(records)} reviewed entries.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["propose", "build"])
    parser.add_argument("--days", type=int, choices=range(1, 32), default=7)
    parser.add_argument("--report", type=Path, default=Path("candidates.md"))
    args = parser.parse_args()
    if args.command == "propose":
        propose(args.days, args.report)
    else:
        build()

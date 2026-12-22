"""Bundle the static site for offline review. Run from any working directory."""
import base64
from pathlib import Path
import re
import sys

root = Path(__file__).resolve().parent.parent
target = Path(sys.argv[1]) if len(sys.argv) == 2 else root.parent / "awesome-VLLMs-local.html"
if target.resolve() == (root / "index.html").resolve():
    sys.exit("Choose a path other than the site entry point.")
html = (root / "index.html").read_text(encoding="utf-8")
svg = base64.b64encode((root / "assets/mark.svg").read_bytes()).decode("ascii")
html = html.replace("assets/mark.svg", "data:image/svg+xml;base64," + svg)
html = html.replace('href="./index.html"', 'href="' + target.name + '"')
css = (root / "assets/style.css").read_text(encoding="utf-8")
html = html.replace('<link rel="stylesheet" href="assets/style.css">', "<style>" + css + "</style>")
scripts = []
for tag, path in re.findall(r'(<script defer src="([^"]+)"></script>)', html):
    source = (root / path).read_text(encoding="utf-8")
    scripts.append("<script>" + source.replace("</script", r"<\/script") + "</script>")
    html = html.replace(tag, "")
html = html.replace('<a href="ARCHIVE.md">original paper list</a>',
                    '<a href="https://github.com/JackYFL/awesome-VLLMs/blob/2836f30f9d6959cf84eea166f27ff6ee880f8dee/README.md">original paper list</a>')
target.write_text(html.replace("</body>", "\n".join(scripts) + "\n</body>"), encoding="utf-8")
print(target)

"""Tabla de contribuciones (commits) por integrante, en Markdown.

Uso (desde la raíz del repo):  python scripts/contributions.py
Si una persona usa varios nombres/correos, unifícalos con un archivo .mailmap.
"""
import subprocess
from collections import defaultdict

log = subprocess.run(
    ["git", "log", "--all", "--numstat", "--use-mailmap", "--format=@@%aN"],
    capture_output=True, text=True, encoding="utf-8", check=True).stdout

stats = defaultdict(lambda: {"commits": 0, "add": 0, "del": 0, "files": set()})
author = None
for line in log.splitlines():
    if line.startswith("@@"):
        author = line[2:]
        stats[author]["commits"] += 1
    elif line.strip() and author:
        a, d, f = line.split("\t", 2)
        if a.isdigit() and d.isdigit():
            stats[author]["add"] += int(a)
            stats[author]["del"] += int(d)
            stats[author]["files"].add(f)

import sys
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

print("| Integrante | Commits | Líneas + | Líneas − | Archivos tocados |")
print("|---|---:|---:|---:|---:|")
for name, s in sorted(stats.items(), key=lambda kv: -kv[1]["commits"]):
    print(f"| {name} | {s['commits']} | {s['add']} | {s['del']} | {len(s['files'])} |")

"""Build report/DLC_A2_CS-2403_report.pdf from report/report.md.

Text in {{...}} is evaluated against the result files, so these numbers come from results/.
"""
import base64
import html
import json
import re
import subprocess
from pathlib import Path

import markdown
import pandas as pd
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
R, OUT = ROOT / "results", ROOT / "report" / "DLC_A2_CS-2403_report.pdf"
t1, t2, t4 = (json.loads((R / f"{k}.json").read_text()) for k in ("t1", "t2", "t4"))
url, order = pd.read_csv(R / "t2_test.csv", index_col=0), pd.read_csv(R / "t4_order.csv", index_col=0)
log, probe = pd.read_csv(R / "t4_test.csv", index_col=[0, 1]), pd.read_csv(R / "t3_probe.csv", index_col=[0, 1])
tf, cnn = url.loc["TF-IDF + LogReg"], url.loc["char CNN"]
co, cou = log.loc[("counts + LogReg", "all test blocks")], log.loc[("counts + LogReg", "unseen sequences")]
ls, lsu = log.loc[("LSTM", "all test blocks")], log.loc[("LSTM", "unseen sequences")]
fc = pd.read_csv(R / "t5_forecast.csv", index_col=0)
fu, fl = fc.loc["URLs, CNN"], fc.loc["log blocks, LSTM"]
brief = (ROOT / "ciso_brief.txt").read_text().strip()


def n(x): return f"{x:,.0f}"
def f2(x): return f"{x:.2f}"
def f3(x): return f"{x:.3f}"
def f4(x): return f"{x:.4f}"
def pc(x): return f"{100 * x:.1f} %"


def row(r):
    return " | ".join([f4(r["PR-AUC"])] + [f4(r[c]) for c in ("F1", "precision", "recall")]
                      + [f"{100 * r['FPR']:.2f} %", n(r["false alarms"]), n(r["missed"])])


def redteam():
    lines = ["| Intent | URL | Technique | Score | Fooled? |", "|---|---|---|---|---|"]
    for r in pd.read_csv(R / "t3_redteam.csv").itertuples():
        technique = r.technique.replace("https://www.", "`hxxps://www.`")
        lines.append(f"| {r.intent} | `{r.url.replace('http', 'hxxp', 1)}` | {technique} | {r.score:.3f} | {'**yes**' if r.fooled == 'YES' else 'no'} |")
    return "\n".join(lines)


SHOTS = [
    ("Task 1", [("T1-1-load", "T1.1 Rows, class balance and unique domains"), ("T1-2-classes", "T1.2 Class comparison and the shortcut"),
                ("T1-3-split", "T1.3 Split by domain with the zero-overlap check"), ("T1-4-baseline", "T1.4 TF-IDF baseline"),
                ("T1-5-format", "T1.5 Format check")]),
    ("Task 2", [("T2-1-vocab", "T2.1 Vocabulary and maximum length"), ("T2-2-model", "T2.2 Model class and parameter count"),
                ("T2-3-train", "T2.3 Training loop"), ("T2-4-curves", "T2.4 Learning curves"),
                ("T2-5-threshold", "T2.5 Threshold from validation"), ("T2-6-test", "T2.6 Test table and confusion matrix")]),
    ("Task 3", [("T3-1-table", "T3.1 Scored red-team table"), ("T3-2-probe", "T3.2 The same edits on the validation split")]),
    ("Task 4", [("T4-1-stats", "T4.1 Sample statistics"), ("T4-2-seen", "T4.2 Split and seen / unseen counts"),
                ("T4-3-counts", "T4.3 Event-count baseline"), ("T4-4-model", "T4.4 Model class"), ("T4-5-train", "T4.5 Training loop"),
                ("T4-6-curves", "T4.6 Learning curves"), ("T4-7-threshold", "T4.7 Thresholds from validation"),
                ("T4-8-test", "T4.8 Test table"), ("T4-9-order", "T4.9 Order test"),
                ("T4-10-examples", "T4.10 Two detected anomalies and one missed anomaly"),
                ("T4-12-clues", "T4.11 How often the clue events occur in train"), ("T4-11-missed", "T4.12 Missed anomalies")]),
    ("Task 5", [("T5-1-urls", "T5.1 predict.py on redteam_urls.csv"), ("T5-2-logs", "T5.2 predict.py on 20 random test blocks"),
                ("T5-3-forecast", "T5.3 Forecast"), ("T5-4-newparents", "T5.4 Recall on new host endings and the path scenario"),
                ("T5-5-brief", "T5.5 CISO brief")]),
]
appendix_a = "<h2 class='newpage'>Appendix A: Screenshots</h2><p>Each screenshot shows the code cell, its execution counter and its output.</p>"
for task, shots in SHOTS:
    appendix_a += f"<h3>{task}</h3>"
    for f, c in shots:
        appendix_a += f"<figure><figcaption>{html.escape(c)}</figcaption><img src='../screenshots/{f}.png'></figure>"

git = subprocess.run(["git", "log", "--format=%h %s"], cwd=ROOT, capture_output=True, text=True).stdout.splitlines()
commit = {k: next(line.split()[0] for line in git if line.split(" ", 1)[1].startswith(f"Task {k}:")) for k in range(1, 6)}
WHO = {1: "Ismadillaev Yerasyl", 2: "Ismadillaev Yerasyl", 3: "Ismadillaev Yerasyl", 4: "Nurislam Kuramys", 5: "Nurislam Kuramys"}
WHAT = {1: "URL analysis, domain split, TF-IDF baseline", 2: "Character-level CNN", 3: "Red team",
        4: "LSTM for HDFS logs", 5: "predict.py, forecast, CISO brief"}
table_b = "\n".join(f"| {k} | {WHAT[k]} | {WHO[k]} | `{commit[k]}` |" for k in range(1, 6))
appendix_b = f"""
## Appendix B: Contributions and AI disclosure

| Task | Content | Responsible member | Commit |
|---|---|---|---|
{table_b}

The responsible member answers for the task in the defence; both members must be able to explain the whole project. All commits were made on one computer, so they carry one author name.

**AI disclosure.** The instructor allowed generative AI for this assignment. We used **Claude (Anthropic)** in the Claude Code app. It wrote the code of the five notebooks, `predict.py` and the report scripts, ran them on our laptop, proposed the ten red-team URLs and the extra checks (T3.2, T4.11, T5.4), and drafted this report and the CISO brief. All numbers come from executing the submitted notebooks on our laptop with the two public datasets.
"""

text = re.sub(r"\{\{(.+?)\}\}", lambda m: str(eval(m[1])), (ROOT / "report/report.md").read_text())


def to_html(t):
    return markdown.markdown(t, extensions=["tables", "sane_lists"])


logo = base64.b64encode((ROOT / "report/logo.png").read_bytes()).decode()
cover = f"""<div class='cover'><img src='data:image/png;base64,{logo}'>
<div><b>DLC - Deep Learning in Cybersecurity Report</b><br><b>School of Cybersecurity</b><br>Fall, 2026<br>Assignment #2</div>
<div><b>Ismadillaev Yerasyl, 241268<br>Nurislam Kuramys, 240406</b><br>Group CS-2403</div>
<div><b>27 of December 2026</b></div></div>
<h1>Assignment Report 2: CNN for phishing URLs and LSTM for log anomalies</h1>"""
CSS = """
body{font-family:'Times New Roman',serif;font-size:10.5pt;line-height:1.25;color:#111;margin:0;text-align:justify}
.cover{height:252mm;display:flex;flex-direction:column;align-items:center;justify-content:space-between;text-align:center;font-size:13pt;line-height:1.4;page-break-after:always;padding-top:8mm;box-sizing:border-box}
.cover img{width:62mm}
h1{font-size:14pt;margin:0 0 6pt;text-align:left} h2{font-size:12.5pt;margin:9pt 0 3pt;text-align:left} h3{font-size:11.5pt;margin:8pt 0 3pt}
h1,h2,h3{page-break-after:avoid} p{margin:0 0 5pt} ul,ol{margin:0 0 5pt;padding-left:16pt} li{margin-bottom:2pt}
table{border-collapse:collapse;width:100%;font-size:9pt;margin:4pt 0 2pt;page-break-inside:avoid;text-align:left} th,td{border:.5pt solid #999;padding:2pt 4pt} th{background:#eee}
code{font-family:Menlo,monospace;font-size:8pt;overflow-wrap:anywhere} img{max-width:100%} p>img{display:block;margin:2pt auto;width:78%}
.cap{font-size:9pt;font-style:italic;margin:1pt 0 7pt;text-align:left} .two img{display:block;width:74%;margin:0 auto 2pt}
.brief{border:.8pt solid #444;padding:5pt 8pt;margin:4pt 0 6pt;page-break-inside:avoid} .newpage{page-break-before:always}
figure{margin:0 0 10pt;page-break-inside:avoid} figure img{display:block;max-height:222mm;width:auto;max-width:100%;border:.4pt solid #ccc} figcaption{font-weight:bold;font-size:10pt;margin-bottom:2pt}
"""
doc = f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><style>{CSS}</style></head><body>{cover}{to_html(text)}{appendix_a}{to_html(appendix_b)}</body></html>"
assert "{{" not in text and "}}" not in text
tmp = ROOT / "report" / "_tmp.html"
tmp.write_text(doc, encoding="utf-8")
try:
    with sync_playwright() as p:
        page = p.chromium.launch(channel="chrome", headless=True).new_page()
        page.goto(tmp.as_uri())
        page.wait_for_load_state("networkidle")
        page.pdf(path=str(OUT), format="A4", print_background=True, display_header_footer=True, header_template="<span></span>",
                 footer_template="<div style='font-size:8px;width:100%;text-align:center;color:#666'>DLC Assignment 2 · CS-2403 · page <span class='pageNumber'></span> / <span class='totalPages'></span></div>",
                 margin={"top": "17mm", "bottom": "16mm", "left": "19mm", "right": "19mm"})
finally:
    tmp.unlink()
print("wrote", OUT.relative_to(ROOT))

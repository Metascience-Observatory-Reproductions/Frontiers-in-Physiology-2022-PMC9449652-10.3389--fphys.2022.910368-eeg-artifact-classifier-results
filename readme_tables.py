"""Print the README's published-vs-generated HTML table from compare.csv (rows shown: all of 10 s, then the
first and last row of the 30 s and 60 s blocks the screen flagged).  Run replay.py first."""
import csv

rows = list(csv.DictReader(open("compare.csv", encoding="utf-8")))
DS = ["SCEEG", "SSCEEG1", "SSCEEG2", "RCEEG"]
show = list(range(0, 16)) + [16, 27, None, 32, 43]
out = ["<table>", "<tr><th rowspan=2>Length (s)</th><th rowspan=2>Classifier</th><th rowspan=2>Metric</th>"
       + "".join(f"<th colspan=2>{d}</th>" for d in DS) + "</tr>",
       "<tr>" + "<th>published</th><th>generated</th>" * 4 + "</tr>"]
for i in show:
    if i is None:
        out.append("<tr><td colspan=11>... (other rows: see compare.csv)</td></tr>")
        continue
    r = rows[i]
    cells = ""
    for d in DS:
        pub, gen = r[f"{d}_published"], float(r[f"{d}_generated"])
        off = float(r[f"{d}_diff"])
        mark = "" if abs(off) < 0.006 else (" *" if abs(off - round(off)) < 0.006 else " ?")
        cells += f"<td>{pub}{mark}</td><td>{gen:.2f}</td>"
    out.append(f"<tr><td>{r['Length (s)']}</td><td>{r['Classifier']}</td><td>{r['Metric']}</td>{cells}</tr>")
out.append("</table>")
print("\n".join(out))

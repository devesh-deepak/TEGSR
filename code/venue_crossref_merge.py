"""Merge the two raw Crossref runs of the venue-scout into results/venue_crossref_counts.{json,csv}.
Usage:  python -I venue_crossref_merge.py ../results      (reads venue_crossref_raw_main.json + venue_crossref_raw_extra.json)
"""
import csv, json, pathlib, sys
res = pathlib.Path(sys.argv[1])
a = json.loads((res / "venue_crossref_raw_main.json").read_text())
b = json.loads((res / "venue_crossref_raw_extra.json").read_text())
merged = dict(a)
merged.update({k: v for k, v in b.items() if "misc skip" not in k and "IQA check" not in k})
meta = {"generated": "2026-12-10",
        "source": "Crossref REST API api.crossref.org/journals/<ISSN>/works; filter from-pub-date:2024-01-01,until-pub-date:2026-12-31,type:journal-article; "
                  "query.title='super-resolution' (+'super resolution') and 'image quality assessment', rows=1000; counts are TITLE-regex matches (lower bounds)",
        "regex_SR": "super[\\s\\-\\u2010-\\u2015\\u2212]?resol|\\bSISR\\b|\\bupscal",
        "regex_QA": "quality|assess|metric|evaluat|benchmark|perceptual|\\bIQA\\b|hallucinat|fidelity|human|subjective",
        "regex_IQA": "image quality|quality assessment|\\bIQA\\b|quality metric|perceptual quality|quality evaluation|quality index|quality measure"}
(res / "venue_crossref_counts.json").write_text(json.dumps({"_meta": meta, "venues": merged}, indent=1))
rows = []
for k, v in merged.items():
    if "error" in v:
        continue
    tot = v.get("total_articles_2024_2026")
    rows.append([k, v["issn"], tot, v["sr_title_count"], v["srqa_title_count"], v["iqa_title_count"],
                 round(100 * v["sr_title_count"] / tot, 2) if tot else "", round(100 * v["iqa_title_count"] / tot, 2) if tot else ""])
rows.sort(key=lambda r: -(r[5] / r[2] if r[2] else 0))
with open(res / "venue_crossref_counts.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["venue", "issn", "total_articles_2024_2026", "sr_titled", "sr_and_qa_titled", "iqa_titled", "sr_pct", "iqa_pct"])
    w.writerows(rows)
print("wrote", len(rows), "venues")

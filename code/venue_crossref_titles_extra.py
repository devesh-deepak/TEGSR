import json, re, sys, time, urllib.request, urllib.parse, pathlib
OUT = pathlib.Path(sys.argv[1])
UA = {"User-Agent": "venue-scout-bibliometrics/1.0 (research; generic client)"}
VENUES = [
 ("IEEE Trans. Consumer Electronics",["0098-3063","1558-4127"]),
 ("IEEE TETCI",["2471-285X"]),
 ("Information Fusion",["1566-2535","1872-6305"]),
 ("IT Professional (IQA check)",["1520-9202","1941-045X"]),
 ("IEEE Trans. Instrumentation & Measurement",["0018-9456","1557-9662"]),
 ("Image Processing On Line / misc skip",["2105-1232"]),
]
SR_RE = re.compile(r"super[\s\-\u2010-\u2015\u2212]?resol|\bSISR\b|\bupscal", re.I)
QA_RE = re.compile(r"quality|assess|metric|evaluat|benchmark|perceptual|\bIQA\b|hallucinat|fidelity|human|subjective", re.I)
IQA_RE = re.compile(r"image quality|quality assessment|\bIQA\b|quality metric|perceptual quality|quality evaluation|quality index|quality measure", re.I)

def get(url):
    err = None
    for a in range(5):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                time.sleep(0.6)
                return json.load(r)
        except Exception as e:
            err = e
            time.sleep(3 * (a + 1))
    print("FAILED", url[:120], err, flush=True)
    return None

def fetch(issn, q, rows=1000):
    f = "from-pub-date:2024-01-01,until-pub-date:2026-12-31,type:journal-article"
    url = ("https://api.crossref.org/journals/%s/works?query.title=%s&filter=%s&rows=%d&select=DOI,title,issued,page,volume"
           % (issn, urllib.parse.quote(q), f, rows))
    d = get(url)
    return d["message"] if d else None

def yr(i):
    return i.get("issued", {}).get("date-parts", [[None]])[0][0]

res = json.loads(OUT.read_text()) if OUT.exists() else {}
for name, issns in VENUES:
    if name in res:
        continue
    row = {"issn": None}
    m = None
    for issn in issns:
        m = fetch(issn, "super-resolution")
        if m and m.get("total-results", 0) > 0:
            row["issn"] = issn
            break
    if row["issn"] is None:
        res[name] = {"error": "no results"}
        print(name, "NO RESULTS", flush=True)
        continue
    items = m["items"]
    sr = [i for i in items if i.get("title") and SR_RE.search(i["title"][0])]
    srqa = [i for i in sr if QA_RE.search(i["title"][0])]
    m1b = fetch(row["issn"], "super resolution")
    if m1b:
        seen = {i["DOI"] for i in items}
        items = items + [i for i in m1b["items"] if i["DOI"] not in seen]
        sr = [i for i in items if i.get("title") and SR_RE.search(i["title"][0])]
        srqa = [i for i in sr if QA_RE.search(i["title"][0])]
    tot = get("https://api.crossref.org/journals/%s/works?filter=from-pub-date:2024-01-01,until-pub-date:2026-12-31,type:journal-article&rows=0" % row["issn"])
    row["total_articles_2024_2026"] = tot["message"]["total-results"] if tot else None
    m2 = fetch(row["issn"], "image quality assessment")
    iqa = [i for i in (m2["items"] if m2 else []) if i.get("title") and IQA_RE.search(i["title"][0])]
    row.update({
        "sr_title_count": len(sr),
        "sr_by_year": {str(y): sum(1 for i in sr if yr(i) == y) for y in (2024, 2025, 2026)},
        "srqa_title_count": len(srqa),
        "iqa_title_count": len(iqa),
        "total_returned_sr_query": len(items),
        "crossref_total_for_query": m.get("total-results"),
        "srqa_examples": [{"doi": i["DOI"], "title": i["title"][0], "year": yr(i)} for i in srqa[:12]],
        "iqa_examples": [{"doi": i["DOI"], "title": i["title"][0], "year": yr(i)} for i in iqa[:8]],
    })
    res[name] = row
    print(f"{name:42s} SR-title={row['sr_title_count']:4d} (24/25/26: {row['sr_by_year']['2024']}/{row['sr_by_year']['2025']}/{row['sr_by_year']['2026']}) SR&QA-title={row['srqa_title_count']:3d} IQA-title={row['iqa_title_count']:3d}", flush=True)
    OUT.write_text(json.dumps(res, indent=1))
OUT.write_text(json.dumps(res, indent=1))
print("DONE", flush=True)

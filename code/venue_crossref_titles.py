import json, re, sys, time, urllib.request, urllib.parse, pathlib
OUT = pathlib.Path(sys.argv[1])
UA = {"User-Agent": "venue-scout-bibliometrics/1.0 (research; generic client)"}
VENUES = [
 ("IEEE Access",["2169-3536"]),
 ("IEEE OJ Signal Processing",["2644-1322"]),
 ("IEEE Signal Processing Letters",["1070-9908","1558-2361"]),
 ("IEEE Trans. Multimedia",["1520-9210","1941-0077"]),
 ("IEEE TCSVT",["1051-8215","1558-2205"]),
 ("IEEE Trans. Image Processing",["1057-7149","1941-0042"]),
 ("IEEE MultiMedia",["1070-986X","1941-0166"]),
 ("IT Professional",["1520-9202","1941-045X"]),
 ("IEEE OJ Computer Society",["2644-1268"]),
 ("IEEE Trans. Broadcasting",["0018-9316","1557-9611"]),
 ("IEEE Trans. Computational Imaging",["2573-0436","2333-9403"]),
 ("IEEE CG&A",["0272-1716","1558-1756"]),
 ("Signal Processing: Image Communication",["0923-5965","1879-2677"]),
 ("J. Visual Commun. Image Repr.",["1047-3203","1095-9076"]),
 ("Pattern Recognition Letters",["0167-8655","1872-7344"]),
 ("Displays",["0141-9382","1872-7387"]),
 ("Image and Vision Computing",["0262-8856","1872-8138"]),
 ("Neurocomputing",["0925-2312","1872-8286"]),
 ("EURASIP/J. Image Video Process.",["1687-5281","1687-5176"]),
 ("IET Image Processing",["1751-9659","1751-9667"]),
 ("MDPI J. Imaging",["2313-433X"]),
 ("ACM TOMM",["1551-6857","1551-6865"]),
 ("Computer Vision and Image Understanding",["1077-3142","1090-235X"]),
 ("Signal Processing (Elsevier)",["0165-1684","1872-7557"]),
 ("Multimedia Tools and Applications",["1380-7501","1573-7721"]),
 ("The Visual Computer",["0178-2789","1432-2315"]),
 ("Journal of Electronic Imaging",["1017-9909","1560-229X"]),
 ("Quality and User Experience",["2366-0139","2366-0147"]),
 ("IEEE Trans. Artificial Intelligence",["2691-4581"]),
 ("Pattern Recognition",["0031-3203","1873-5142"]),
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

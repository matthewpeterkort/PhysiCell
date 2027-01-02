"""Public read-only retrieval. Execute inside OpenShell, including PDF parsing."""
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.parse import quote, urlencode, urljoin, urlsplit

ROOT = Path("/sandbox/.openclaw/research")
RUNTIME = ROOT.parent / "paper-runtime"
EPMC = "https://www.ebi.ac.uk/europepmc/webservices/rest/"
CROSS = "https://api.crossref.org/works"
ALEX = "https://api.openalex.org/works"
S2 = "https://api.semanticscholar.org/graph/v1/paper/"
PUBLISHERS = set("""www.nature.com pmc.ncbi.nlm.nih.gov arxiv.org www.biorxiv.org
www.medrxiv.org journals.plos.org link.springer.com www.science.org www.pnas.org
elifesciences.org europepmc.org www.ebi.ac.uk""".split())
HOSTS = PUBLISHERS | {"api.crossref.org", "api.openalex.org", "api.semanticscholar.org"}
ERRORS = (ValueError,TypeError,KeyError,IndexError,AttributeError,OSError,subprocess.SubprocessError,ET.ParseError)


def doi(value):
    value = re.sub(r"^(?:https?://(?:dx\.)?doi.org/|doi:\s*)", "", value.strip(), flags=re.I)
    return value.lower() if re.fullmatch(r"10\.\d{4,9}/[-._;()/:a-zA-Z0-9]+", value) else ""


def allowed(url, hosts):
    parsed = urlsplit(url)
    return (len(url) <= 2048 and parsed.scheme == "https" and parsed.netloc.lower() in hosts
            and not re.search(r"[\s\\\x00-\x1f]",url))


def get(url, *, document=False):
    """No ambient credentials, automatic redirects, arbitrary hosts, or request bodies."""
    limit = 32*1024**2 if document else 2*1024**2
    timeout = 30 if document else 7
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp)/"body"
        for _ in range(4):
            if not allowed(url, PUBLISHERS if document else HOSTS):
                raise ValueError("destination outside the public source list")
            output = subprocess.run(["/usr/bin/curl","-q","-sS","--proto","=https","--connect-timeout","4",
                "--max-time",str(timeout),"--max-filesize",str(limit),"-o",str(target),
                "-w","%{http_code}\n%{redirect_url}","--",url], capture_output=True, timeout=timeout+2)
            code, _, location = output.stdout.decode().partition("\n")
            if output.returncode:
                raise ValueError("curl failure "+str(output.returncode))
            if code in {"301","302","303","307","308"} and location:
                url = urljoin(url,location)
                continue
            if code != "200" or not 0 < target.stat().st_size <= limit:
                raise ValueError("HTTP "+code+" or invalid size")
            return target.read_bytes(), url
    raise ValueError("too many redirects")


def words(title):
    return set(re.findall(r"[a-z0-9]{3,}", title.lower())) - {
        "the","and","with","from","for","pdf","doi","www","https","http","article","full","text"}


def relevant(query, title):
    terms = words(query)
    return len(terms & words(title)) / max(1,len(terms))


def metadata(provider, query):
    def read(url):
        return json.loads(get(url)[0])

    key = doi(query)
    escaped = quote(key, safe="/")
    if provider == "Crossref":
        url = CROSS+"/"+escaped if key else CROSS+"?"+urlencode({"query.bibliographic":query,"rows":6})
        data = read(url)["message"]
        for r in ([data] if key else data["items"]):
            links=[a["URL"] for a in r.get("link",[]) if a.get("content-type")=="application/pdf"]
            if re.fullmatch(r"10\.1371/journal\.pone\.\d+", r["DOI"]):
                links.append("https://journals.plos.org/plosone/article/file?id="+r["DOI"]+"&type=printable")
            yield r["title"][0],r["DOI"],r.get("URL"),links
    elif provider == "OpenAlex":
        url = ALEX+"/https://doi.org/"+escaped if key else ALEX+"?"+urlencode({"search":query,"per_page":6})
        data = read(url)
        for r in ([data] if key else data["results"]):
            yield r["title"],r.get("doi") or "",r["id"],[a.get("pdf_url") for a in r["locations"] if a.get("is_oa")]
    elif provider == "EuropePMC":
        query = 'DOI:"'+key+'"' if key else query
        data = read(EPMC+"search?"+urlencode(dict(query=query,pageSize=6,format="json")))
        for r in data["resultList"]["result"]:
            pmc = r.get("pmcid","")
            links = [EPMC+pmc+"/fullTextXML"] if r.get("isOpenAccess")=="Y" and re.fullmatch(r"PMC\d+",pmc) else []
            yield r["title"],r.get("doi",""),"https://europepmc.org/article/"+r["source"]+"/"+r["id"],links
    elif provider == "SemanticScholar" and key:
        r=read(S2+"DOI:"+escaped+"?fields=title,externalIds,openAccessPdf,url")
        yield r["title"],r["externalIds"]["DOI"],r.get("url"),[(r.get("openAccessPdf") or {}).get("url")]


SOURCE_PROVIDERS = ("Crossref", "EuropePMC", "OpenAlex", "SemanticScholar")


def discover(provider, query):
    if provider not in SOURCE_PROVIDERS or not isinstance(query, str) or not 0 < len(query.strip()) <= 320:
        raise ValueError("Supply a supported provider and a short public query")
    query = query.strip()
    key = doi(query)
    rows = []
    for title, identifier, url, links in metadata(provider, query):
        identifier = doi(identifier)
        if not title or (key and key != identifier):
            continue
        score = 1 if key else relevant(query, title)
        if score < 0.4:
            continue
        public = [link.replace("http://", "https://", 1) if link.startswith("http://") else link
                  for link in links if isinstance(link, str)]
        rows.append({"title": title[:400], "doi": identifier, "url": (url or "")[:500],
                     "score": round(score, 3), "via": [provider],
                     "fulltext": list(dict.fromkeys(link for link in public if allowed(link, PUBLISHERS)))[:6]})
    return {"records": sorted(rows, key=lambda row: (-row["score"], not row["fulltext"]))[:6],
            "kind": "discovery-only"}


def pdf_pages(data):
    sys.path.insert(0,str(RUNTIME))
    import pypdfium2 as pdf
    document=pdf.PdfDocument(data)
    ocr=None
    try:
        if not 1<=len(document)<=80:
            raise ValueError("PDF outside 1–80 page budget")
        for page in document:
            text=page.get_textpage().get_text_bounded()
            method="pdf"
            if len(words(text))<30:
                import tesserocr
                if ocr is None:
                    os.environ["OMP_THREAD_LIMIT"]="1"
                    ocr=tesserocr.PyTessBaseAPI(path=str(RUNTIME/"tessdata"),lang="eng")
                w,h=page.get_size()
                scale=min(4.5,4200/max(w,h),math.sqrt(10_000_000/(w*h)))
                bitmap=page.render(scale=scale)
                ocr.SetImage(bitmap.to_pil())
                text=ocr.GetUTF8Text()
                method="ocr"
            yield method,text.strip()
            page.close()
    finally:
        if ocr:
            ocr.End()
        document.close()


def article_pages(data, key):
    if data[:5]==b"%PDF-":
        return list(pdf_pages(data))
    if b"<!ENTITY" in data or b"<article" not in data[:8192]:
        raise ValueError("not a PDF or full article XML")
    root=ET.fromstring(data)
    meta=root.find("./front/article-meta")
    if root.tag!="article" or meta is None or root.find("body") is None:
        raise ValueError("missing article body")
    if not key or key not in [doi(x.text or "") for x in meta.findall("article-id[@pub-id-type='doi']")]:
        raise ValueError("article DOI mismatch")
    title=" ".join(meta.find("title-group/article-title").itertext())
    return [("xml",title+"\n"+"\n".join(section.itertext())) for section in root.find("body")]


def store(root, name, data):
    root.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=root,delete=False) as f:
        f.write(data)
    os.replace(f.name,root/name)


def extract(data, url, project, root=ROOT):
    key=doi(project["source"])
    pages=article_pages(data,key)
    if not pages or len("".join(t for _,t in pages))<800:
        raise ValueError("no substantial article body")
    title=project["title"]
    front=" ".join(t for _,t in pages[:2])[:5500]
    if len(words(title))<3 or relevant(title,front)<0.8:
        raise ValueError("article title mismatch")
    if pages[0][0]=="pdf" and key and key not in front.lower():
        # A title match alone cannot authenticate a downloaded PDF.
        pages=[("title-only" if method=="pdf" else method,text) for method,text in pages]
    sha=hashlib.sha256(data).hexdigest()
    prefix="source-"+sha[:20]
    receipt=dict(source=project["source"],url=url,sha256=sha,
                 identity="doi-and-title" if key and key in front.lower() else "title-only",
                 pages={})
    for i,(method,text) in enumerate(pages,1):
        if not text:
            continue
        content=text.encode()
        if len(content)>500000:
            raise ValueError("oversized page")
        name=f"{prefix}-{i}.txt"
        store(root,name,content)
        receipt["pages"][str(root/name)]=dict(method=method,number=i,sha256=hashlib.sha256(content).hexdigest())
    store(root,prefix+(".pdf" if data.startswith(b"%PDF-") else ".xml"),data)
    store(root,prefix+".json",json.dumps(receipt,indent=2).encode())
    return receipt


def download_by_doi(key, provider, index):
    port = os.environ.get("ARC_PAPER_DOWNLOAD_PORT", "")
    if not port.isascii() or not port.isdecimal() or not 1024 <= int(port) <= 65535:
        raise ValueError("paper download service is unavailable")
    token = (ROOT / "paper-download.token").read_bytes().strip()
    if not re.fullmatch(rb"[A-Za-z0-9_-]{43}", token):
        raise ValueError("invalid paper download token")
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / "body"
        result = subprocess.run(
            ["/usr/bin/curl", "-q", "-sS", "--config", "-", "--proto", "=https", "--max-time", "32",
             "--max-filesize", str(32 * 1024**2), "--output", str(target),
             "--write-out", "%{http_code}\n%{header_json}",
             f"https://host.openshell.internal:{port}/v1/papers/{provider}/{index}/{quote(key, safe='/')}"],
            input=b'header = "Authorization: Bearer ' + token + b'"\n',
            capture_output=True, check=True, timeout=34,
        )
        status, _, header_data = result.stdout.partition(b"\n")
        if status == b"410":
            return None
        if status != b"200":
            raise ValueError("Paper downloader returned HTTP " + status.decode("ascii", errors="replace"))
        headers = json.loads(header_data)
        data = target.read_bytes()
        if not data.startswith(b"%PDF-") or hashlib.sha256(data).hexdigest() != headers["x-paper-sha256"][0]:
            raise ValueError("paper download response did not match its PDF digest")
        return data, headers["x-paper-source"][0]


def retrieve(request):
    project, route = request["paper"], request["route"]
    key = doi(project["source"]) or doi(route.get("doi") or "")
    method = route["method"]
    if method == "imported":
        imported = imported_pdf(key) if key else None
        if imported is None:
            return {"status": "unavailable"}
        receipt = json.loads(Path(imported["manifest"]).read_text())
        return {"status": "reported", "manifest": imported["manifest"], "receipt": receipt}
    if method == "direct":
        payload, final = get(route.get("url", project["source"]), document=True)
    elif method == "provider" and key:
        fetched = download_by_doi(key, route["provider"], route["index"])
        if fetched is None:
            return {"status": "no-candidate"}
        payload, final = fetched
    else:
        return {"status": "unavailable"}
    receipt = extract(payload, final, dict(project, source=key) if key else project)
    return {"status": "reported", "receipt": receipt, "manifest": str(ROOT / f"source-{receipt['sha256'][:20]}.json")}


def imported_pdf(key, root=ROOT):
    imports = root / "imports"
    for manifest in sorted(imports.glob("source-*.json")):
        try:
            receipt = json.loads(manifest.read_text())
            if receipt["source"] != key or not receipt["pages"]:
                continue
            pdf = manifest.with_suffix(".pdf")
            if pdf.stat().st_size > 32 * 1024**2:
                continue
            if hashlib.sha256(pdf.read_bytes()).hexdigest() == receipt["sha256"]:
                return dict(manifest=str(manifest), pages=len(receipt["pages"]),
                            identity=receipt.get("identity", "title-only"),
                            source="operator-supplied")
        except ERRORS:
            continue
    return None


if __name__ == "__main__":
    try:
        mode, argument = sys.argv[1:]
        request = json.loads(argument)
        if mode == "retrieve":
            answer = retrieve(request)
        elif mode == "discover":
            answer = discover(request["provider"], request["query"])
        else:
            raise ValueError("Use a single discover or retrieve operation")
        print(json.dumps(answer, ensure_ascii=True))
    except ERRORS as error:
        print(json.dumps({"status": "unavailable", "detail": str(error)[:180]}))

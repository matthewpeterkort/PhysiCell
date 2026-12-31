"""Public read-only retrieval. Execute inside OpenShell, including PDF parsing."""
import hashlib
import html
import json
import math
import os
from html.parser import HTMLParser
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from urllib.parse import parse_qs, quote, urlencode, urljoin, urlsplit
import xml.etree.ElementTree as ET

ROOT = Path("/sandbox/.openclaw/research")
RUNTIME = ROOT.parent / "paper-runtime"
EPMC = "https://www.ebi.ac.uk/europepmc/webservices/rest/"
CROSS = "https://api.crossref.org/works"
ALEX = "https://api.openalex.org/works"
S2 = "https://api.semanticscholar.org/graph/v1/paper/"
JINA = "https://r.jina.ai/https://www.bing.com/search?"
PUBLISHERS = set("""www.nature.com pmc.ncbi.nlm.nih.gov arxiv.org www.biorxiv.org
www.medrxiv.org journals.plos.org link.springer.com www.science.org www.pnas.org
elifesciences.org europepmc.org www.ebi.ac.uk""".split())
HOSTS = PUBLISHERS | {"api.crossref.org","api.openalex.org","api.semanticscholar.org","r.jina.ai",
                     "html.duckduckgo.com"}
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
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp)/"body"
        for _ in range(4):
            if not allowed(url, PUBLISHERS if document else HOSTS):
                raise ValueError("destination outside the public source list")
            output = subprocess.run(["/usr/bin/curl","-q","-sS","--proto","=https","--connect-timeout","4",
                "--max-time","30" if document else "7","--max-filesize",str(limit),"-o",str(target),
                "-w","%{http_code}\n%{redirect_url}","--",url], capture_output=True, timeout=18)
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
    key = doi(query)
    escaped = quote(key,safe="/")
    read = lambda url: json.loads(get(url)[0])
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


class DuckResults(HTMLParser):
    def __init__(self):
        super().__init__()
        self.results=[]
        self.link=None

    def handle_starttag(self,tag,attrs):
        props=dict(attrs)
        if tag=="a" and "result__a" in (props.get("class") or "").split():
            self.link=props.get("href") or ""
            self.title=[]

    def handle_data(self,data):
        if self.link:
            self.title.append(data)

    def handle_endtag(self,tag):
        if tag=="a" and self.link:
            parsed=urlsplit(self.link)
            url=parse_qs(parsed.query).get("uddg",[self.link])[0]
            if url.startswith("https://") and len(url)<=2048:
                self.results.append(("".join(self.title),"",url,[]))
            self.link=None


def duck_results(query):
    data=get("https://html.duckduckgo.com/html/?"+urlencode({"q":query}))[0].decode(errors="replace")
    if "challenge-form" in data or "anomaly-modal" in data:
        raise ValueError("search challenge")
    parser=DuckResults()
    parser.feed(data)
    return parser.results


def web_results(query):
    data = get(JINA+urlencode({"q":query}))[0].decode(errors="replace")
    if re.search("verify you are human|unusual traffic|captcha",data,re.I):
        raise ValueError("search challenge")
    for title, url in re.findall(r"\[([^\]\n]{4,300})\]\((https://[^)\s]+)\)",data):
        if urlsplit(url).hostname in ("bing.com","www.bing.com") and "/ck/" in url:
            import base64
            link = parse_qs(urlsplit(url).query).get("u",[""])[0]
            if not link.startswith("a1"):
                continue
            try:
                url = base64.urlsafe_b64decode(link[2:]+"===").decode()
            except ValueError:
                continue
        if url.startswith("https://") and len(url)<=2048 and relevant(query,title)>=0.5:
            yield re.sub(r"\*+", "", html.unescape(title)), "", url, []


def search(query, scope="papers"):
    if scope not in ("papers","web") or not isinstance(query,str) or not 0<len(query.strip())<=320:
        raise ValueError("Expected a public query up to 320 characters")
    query=query.strip()
    embedded=re.search(r"\b10\.\d{4,9}/[-._;()/:a-zA-Z0-9]+",query)
    if embedded:
        query=embedded[0].rstrip(".,;")
    key=doi(query)
    items={}
    alternate=None
    providers={}
    routes=["Crossref","EuropePMC","OpenAlex"]
    if key:
        routes.append("SemanticScholar")
    if scope=="web" and not key:
        routes[:0]=["Bing","DuckDuckGo"]
    for provider in routes:
        hits=0
        try:
            if provider=="Bing":
                results=web_results(query)
            elif provider=="DuckDuckGo":
                results=duck_results(query)
            else:
                results=metadata(provider,query)
            for title,identifier,url,links in results:
                identifier=doi(identifier)
                if not title or (key and key!=identifier):
                    continue
                score=1 if key else relevant(query,title)
                if not key and identifier and provider != "Bing":
                    terms=words(query)-{"download","abstract","paper","research"}
                    matches=terms & words(title)
                    if len(matches)>=1 and identifier.split("/")[-1] in terms:
                        score=max(score,0.9)
                if score < 0.4:
                    if not alternate and identifier and score>=0.3 and len(words(query)&words(title))>=2:
                        alternate=identifier
                    continue
                row=items.setdefault(identifier or url,dict(title=title[:400],doi=identifier,url=(url or "")[:500],
                                     score=round(score,3),via=[],fulltext=[]))
                row["via"].append(provider)
                for link in links:
                    if link and link.startswith("http://"):
                        link="https://"+link[7:]
                    if link and allowed(link,PUBLISHERS) and link not in row["fulltext"]:
                        row["fulltext"].append(link)
                hits+=1
            providers[provider]=hits
        except ERRORS as e:
            providers[provider]=str(e)[:90]
    ranked=sorted(items.values(),key=lambda r:(-r["score"],-len(r["via"]),not r["fulltext"]))
    if not ranked and alternate:
        return search(alternate)
    return dict(records=ranked[:6],providers=providers,kind="discovery-only")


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
    receipt=dict(source=project["source"],url=url,sha256=sha,pages={})
    for i,(method,text) in enumerate(pages,1):
        if not text:
            continue
        content=text.encode()
        if len(content)>500000:
            raise ValueError("oversized page")
        name=f"{prefix}-{i}.txt"
        store(root,name,content)
        receipt["pages"]["research/"+name]=dict(method=method,number=i,sha256=hashlib.sha256(content).hexdigest())
    store(root,prefix+(".pdf" if data.startswith(b"%PDF-") else ".xml"),data)
    store(root,prefix+".json",json.dumps(receipt,indent=2).encode())
    return receipt


def recover(project, root=ROOT, result=None):
    source=project["source"]
    key=doi(source)
    urls=[]
    if allowed(source,PUBLISHERS):
        urls.append(source)
    if result is None:
        result=search(key or project["title"])
    for row in result["records"]:
        if key or relevant(project["title"],row["title"])>=0.9:
            urls.extend(row["fulltext"])
    attempts=[]
    for url in list(dict.fromkeys(urls))[:3]:
        try:
            data,final=get(url,document=True)
            return dict(receipt=extract(data,final,project,root),providers=result["providers"],attempts=attempts)
        except Exception as e:
            attempts.append(dict(host=urlsplit(url).hostname,reason=str(e)[:140]))
    return dict(receipt=None,providers=result["providers"],attempts=attempts)


def fetch_article(query):
    key=doi(query)
    if not key:
        raise ValueError("Supply one DOI for public full text")
    results=search(key)
    if not results["records"]:
        return results
    article=recover(dict(title=results["records"][0]["title"],source=key),result=results)
    receipt=article.pop("receipt")
    if receipt:
        article["manifest"]="research/source-"+receipt["sha256"][:20]+".json"
        article["pages"]=len(receipt["pages"])
    else:
        article["unavailable"]=True
    return article


if __name__=="__main__":
    try:
        mode,query=sys.argv[1:]
        if mode=="recover":
            answer=recover(json.loads(query))
        elif mode=="fulltext":
            answer=fetch_article(query)
        else:
            answer=search(query,mode)
        print(json.dumps(answer,ensure_ascii=True))
    except Exception as exc:
        print(json.dumps(dict(error=str(exc)[:180])))

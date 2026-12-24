"""Download PubMed abstracts for a query with NCBI E-utilities (standard library only).

Example:
    python examples/fetch_pubmed.py --query "(diabetes OR hypertension OR cancer OR asthma) AND treatment AND hasabstract" \
        --max 3000 --out abstracts.json
    python examples/fetch_pubmed.py --pmids examples/pmids.txt --out abstracts.json   # re-fetch the bundled sample
"""
import argparse, json, time, urllib.parse, urllib.request
import xml.etree.ElementTree as ET

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"

def get(endpoint, **params):
    url = f"{EUTILS}/{endpoint}?{urllib.parse.urlencode(params)}"
    with urllib.request.urlopen(url, timeout=60) as resp:
        return resp.read()

def search(query, retmax):
    data = json.loads(get("esearch.fcgi", db="pubmed", term=query, retmax=retmax, retmode="json", sort="relevance"))
    return data["esearchresult"]["idlist"]

def fetch(pmids, batch=300):
    docs = []
    for i in range(0, len(pmids), batch):
        root = ET.fromstring(get("efetch.fcgi", db="pubmed", rettype="xml", id=",".join(pmids[i:i + batch])))
        for art in root.iter("PubmedArticle"):
            text = " ".join("".join(a.itertext()) for a in art.iter("AbstractText")).strip()
            if len(text) > 300:
                docs.append({"pmid": art.findtext(".//PMID"), "text": text})
        time.sleep(0.4)  # stay under NCBI's 3 requests/second limit
    return docs

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--query", help="PubMed search query")
    src.add_argument("--pmids", help="file with one PMID per line")
    ap.add_argument("--max", type=int, default=3000, help="maximum number of search results")
    ap.add_argument("--out", default="abstracts.json")
    args = ap.parse_args()
    pmids = search(args.query, args.max) if args.query else open(args.pmids).read().split()
    docs = fetch(pmids)
    json.dump(docs, open(args.out, "w"))
    print(f"{len(docs)} abstracts written to {args.out}")

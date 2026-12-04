#!/usr/bin/env python3
"""
search_to_ris.py - run one search strategy across several academic databases
and save the results as RIS files (one per database + one de-duplicated file),
plus a search log you can use for PRISMA-S style reporting.

Usage
-----
Interactive:
    python search_to_ris.py

Command line:
    python search_to_ris.py \
        --query '("informal caregiver*" OR carer*) AND "peer support"' \
        --databases pubmed europepmc openalex \
        --from-year 2015 --to-year 2026 --out results

Config file (lets you give a different, database-specific query per database):
    python search_to_ris.py --config strategy.json

    {
      "query": "(caregiver* OR carer*) AND \"peer support\"",
      "queries": {
        "scopus": "TITLE-ABS-KEY((caregiver* OR carer*) AND \"peer support\")",
        "openalex": "(caregiver OR carer) AND \"peer support\""
      },
      "databases": ["pubmed", "europepmc", "scopus"],
      "from_year": 2015,
      "to_year": 2026,
      "max_results": 0
    }

Credentials (environment variables)
-----------------------------------
    CONTACT_EMAIL      your email (polite-pool for NCBI / OpenAlex / Crossref-style APIs)
    NCBI_API_KEY       optional, raises PubMed rate limit from 3 to 10 requests/second
    SCOPUS_API_KEY     required for Scopus (Elsevier developer portal)
    SCOPUS_INSTTOKEN   optional institutional token (needed off-campus for some entitlements)
    IEEE_API_KEY       required for IEEE Xplore
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import re
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import requests

CONTACT = os.getenv("CONTACT_EMAIL", "")
SESSION = requests.Session()
SESSION.headers["User-Agent"] = f"search-to-ris/0.1 (mailto:{CONTACT})" if CONTACT else "search-to-ris/0.1"



def parse_ris_entries(ris_path: Path) -> list[dict[str, str]]:
    """Parse a RIS file into a list of dicts (e.g. {'TI': '...', 'AB': '...'})."""
    entries: list[dict[str, str]] = []
    current: dict[str, str] = {}
    last_tag: str | None = None

    with open(ris_path, "r", encoding="utf-8", errors="replace") as f:
        for raw_line in f:
            line = raw_line.rstrip("\r\n")
            if not line.strip():
                continue

            # Standard RIS tag format: "XX  - value"
            if len(line) >= 6 and line[2:6] == "  - ":
                tag = line[:2].strip()
                val = line[6:].strip()
                if tag == "ER":
                    if current:
                        entries.append(current)
                        current = {}
                    last_tag = None
                elif tag == "TY":
                    if current:
                        entries.append(current)
                    current = {"TY": val}
                    last_tag = tag
                else:
                    if tag in current and current[tag]:
                        current[tag] = f"{current[tag]}; {val}"
                    else:
                        current[tag] = val
                    last_tag = tag
            elif last_tag and current:
                # Continuation line for wrapped fields (like abstracts or titles)
                current[last_tag] = f"{current[last_tag]} {line.strip()}".strip()

    if current:
        entries.append(current)
    return entries


def call_gemini_script(script_path: Path, prompt: str, timeout: int = 120) -> str:
    """Call the external Gemini CLI script with `prompt` as a positional argument."""
    proc = subprocess.run(
        [sys.executable, str(script_path), prompt],
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if proc.returncode != 0:
        err = proc.stderr.strip() or proc.stdout.strip() or f"exit code {proc.returncode}"
        raise RuntimeError(f"{script_path.name} failed: {err}")
    return proc.stdout.strip()

# --------------------------------------------------------------------------- #
# Data model + RIS writer
# --------------------------------------------------------------------------- #
@dataclass
class Record:
    source: str
    title: str = ""
    authors: list = field(default_factory=list)
    year: str = ""
    journal: str = ""
    volume: str = ""
    issue: str = ""
    start_page: str = ""
    end_page: str = ""
    doi: str = ""
    abstract: str = ""
    url: str = ""
    issn: str = ""
    accession: str = ""
    keywords: list = field(default_factory=list)
    type: str = "JOUR"


def _clean(s) -> str:
    return re.sub(r"\s+", " ", str(s)).strip()


def _strip_tags(s: str) -> str:
    return _clean(re.sub(r"<[^>]+>", " ", s or ""))


def to_ris(rec: Record) -> str:
    lines = [f"TY  - {rec.type}"]

    def add(tag, val):
        if val:
            lines.append(f"{tag}  - {_clean(val)}")

    add("TI", rec.title)
    for a in rec.authors:
        add("AU", a)
    add("PY", rec.year)
    add("T2", rec.journal)
    add("VL", rec.volume)
    add("IS", rec.issue)
    add("SP", rec.start_page)
    add("EP", rec.end_page)
    add("DO", rec.doi)
    add("AB", rec.abstract)
    add("UR", rec.url)
    add("SN", rec.issn)
    add("AN", rec.accession)
    for k in rec.keywords:
        add("KW", k)
    add("DB", rec.source)
    lines.append("ER  - ")
    return "\r\n".join(lines) + "\r\n"


def write_ris(records, path: Path):
    with open(path, "w", encoding="utf-8", newline="") as f:
        for r in records:
            f.write(to_ris(r))
            f.write("\r\n")


def dedupe(records):
    seen, out = set(), []
    for r in records:
        keys = []
        if r.doi:
            keys.append("doi:" + r.doi.lower())
        t = re.sub(r"[^a-z0-9]", "", r.title.lower())
        if t:
            keys.append(f"t:{t}:{r.year}")
        if any(k in seen for k in keys):
            continue
        seen.update(keys)
        out.append(r)
    return out


# --------------------------------------------------------------------------- #
# HTTP helper with retry / backoff
# --------------------------------------------------------------------------- #
def http_get(url, params=None, headers=None, retries=5, pause=0.0):
    last = None
    for attempt in range(retries):
        try:
            r = SESSION.get(url, params=params, headers=headers, timeout=60)
        except requests.RequestException as e:
            last = e
            time.sleep(2 ** attempt)
            continue
        if r.status_code == 429 or r.status_code >= 500:
            try:
                wait = float(r.headers.get("Retry-After", 2 ** attempt))
            except ValueError:
                wait = 2 ** attempt
            last = RuntimeError(f"HTTP {r.status_code} from {url}")
            time.sleep(wait)
            continue
        r.raise_for_status()
        if pause:
            time.sleep(pause)
        return r
    raise RuntimeError(f"Request failed after {retries} attempts: {last}")


class SkipDatabase(Exception):
    """Raised when a database can't be searched (e.g. missing API key)."""


# --------------------------------------------------------------------------- #
# Adapters. Each returns (records, total_hits_reported, note)
# --------------------------------------------------------------------------- #
def search_pubmed(query, from_year, to_year, max_results):
    base = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
    key = os.getenv("NCBI_API_KEY")
    common = {"db": "pubmed", "tool": "search_to_ris"}
    if CONTACT:
        common["email"] = CONTACT
    if key:
        common["api_key"] = key
    pause = 0.11 if key else 0.35

    p = dict(common, term=query, usehistory="y", retmax=0, retmode="json")
    if from_year or to_year:
        p.update(datetype="pdat", mindate=from_year or "1000", maxdate=to_year or "3000")
    es = http_get(base + "esearch.fcgi", p, pause=pause).json()["esearchresult"]
    if "count" not in es:
        raise RuntimeError(f"PubMed rejected the query: {es.get('ERROR') or es}")
    count = int(es["count"])
    note = "PubMed translation: " + es.get("querytranslation", "")
    if count == 0:
        return [], 0, note
    webenv, qk = es["webenv"], es["querykey"]
    n = min(count, max_results) if max_results else count

    records = []
    for start in range(0, n, 200):
        p = dict(common, query_key=qk, WebEnv=webenv, retstart=start,
                 retmax=min(200, n - start), retmode="xml", rettype="abstract")
        root = ET.fromstring(http_get(base + "efetch.fcgi", p, pause=pause).content)
        for art in root.findall(".//PubmedArticle"):
            records.append(_parse_pubmed_article(art))
        print(f"  pubmed: {len(records)}/{n}", end="\r")
    print()
    return records, count, note


def _text(el):
    return _clean("".join(el.itertext())) if el is not None else ""


def _parse_pubmed_article(art) -> Record:
    mc = art.find("MedlineCitation")
    a = mc.find("Article")
    rec = Record(source="PubMed")
    rec.accession = _text(mc.find("PMID"))
    rec.title = _text(a.find("ArticleTitle"))
    parts = []
    for at in a.findall("Abstract/AbstractText"):
        label, txt = at.get("Label"), _text(at)
        parts.append(f"{label}: {txt}" if label else txt)
    rec.abstract = " ".join(parts)
    for au in a.findall("AuthorList/Author"):
        ln, fn = _text(au.find("LastName")), _text(au.find("ForeName"))
        if ln:
            rec.authors.append(f"{ln}, {fn}" if fn else ln)
        elif au.find("CollectiveName") is not None:
            rec.authors.append(_text(au.find("CollectiveName")))
    pd = a.find("Journal/JournalIssue/PubDate")
    if pd is not None:
        rec.year = _text(pd.find("Year"))
        if not rec.year:
            m = re.search(r"\d{4}", _text(pd.find("MedlineDate")))
            rec.year = m.group(0) if m else ""
    rec.journal = _text(a.find("Journal/Title"))
    rec.volume = _text(a.find("Journal/JournalIssue/Volume"))
    rec.issue = _text(a.find("Journal/JournalIssue/Issue"))
    rec.issn = _text(a.find("Journal/ISSN"))
    pages = _text(a.find("Pagination/MedlinePgn"))
    if pages:
        sp, _, ep = pages.partition("-")
        rec.start_page, rec.end_page = sp.strip(), ep.strip()
    for aid in art.findall("PubmedData/ArticleIdList/ArticleId"):
        if aid.get("IdType") == "doi":
            rec.doi = _text(aid)
    rec.keywords = [_text(k) for k in mc.findall("KeywordList/Keyword") if _text(k)]
    if rec.accession:
        rec.url = f"https://pubmed.ncbi.nlm.nih.gov/{rec.accession}/"
    return rec


def search_europepmc(query, from_year, to_year, max_results):
    url = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
    q = query
    if from_year or to_year:
        q = f"({query}) AND (PUB_YEAR:[{from_year or 1800} TO {to_year or 2100}])"
    params = {"query": q, "format": "json", "resultType": "core",
              "pageSize": 100, "cursorMark": "*"}
    records, total = [], 0
    while True:
        d = http_get(url, params, pause=0.1).json()
        total = int(d.get("hitCount", 0))
        results = d.get("resultList", {}).get("result", [])
        if not results:
            break
        for r in results:
            rec = Record(source="Europe PMC")
            rec.title = _strip_tags(r.get("title", ""))
            for au in r.get("authorList", {}).get("author", []):
                ln, fn = au.get("lastName"), au.get("firstName")
                rec.authors.append(f"{ln}, {fn}" if ln and fn else au.get("fullName", ln or ""))
            if not rec.authors and r.get("authorString"):
                rec.authors = [x.strip() for x in r["authorString"].rstrip(".").split(",") if x.strip()]
            rec.year = str(r.get("pubYear", ""))
            ji = r.get("journalInfo", {})
            rec.journal = ji.get("journal", {}).get("title", "") or r.get("journalTitle", "")
            rec.volume, rec.issue = ji.get("volume", ""), ji.get("issue", "")
            sp, _, ep = (r.get("pageInfo") or "").partition("-")
            rec.start_page, rec.end_page = sp.strip(), ep.strip()
            rec.doi = r.get("doi", "")
            rec.abstract = _strip_tags(r.get("abstractText", ""))
            rec.accession = r.get("pmid") or r.get("id", "")
            rec.keywords = r.get("keywordList", {}).get("keyword", [])
            if r.get("source") and r.get("id"):
                rec.url = f"https://europepmc.org/article/{r['source']}/{r['id']}"
            records.append(rec)
        print(f"  europepmc: {len(records)}/{total}", end="\r")
        if max_results and len(records) >= max_results:
            records = records[:max_results]
            break
        nxt = d.get("nextCursorMark")
        if not nxt or nxt == params["cursorMark"]:
            break
        params["cursorMark"] = nxt
    print()
    return records, total, ""


def _inv_abstract(inv):
    if not inv:
        return ""
    pos = {}
    for word, idxs in inv.items():
        for i in idxs:
            pos[i] = word
    return " ".join(pos[i] for i in sorted(pos))


def search_openalex(query, from_year, to_year, max_results):
    url = "https://api.openalex.org/works"
    params = {"search": query, "per-page": 200, "cursor": "*"}
    flt = []
    if from_year:
        flt.append(f"from_publication_date:{from_year}-01-01")
    if to_year:
        flt.append(f"to_publication_date:{to_year}-12-31")
    if flt:
        params["filter"] = ",".join(flt)
    if CONTACT:
        params["mailto"] = CONTACT
    type_map = {"article": "JOUR", "book": "BOOK", "book-chapter": "CHAP",
                "dissertation": "THES", "preprint": "JOUR", "report": "RPRT"}
    records, total = [], 0
    while True:
        d = http_get(url, params, pause=0.1).json()
        total = d["meta"]["count"]
        results = d.get("results", [])
        if not results:
            break
        for w in results:
            rec = Record(source="OpenAlex")
            rec.title = _clean(w.get("title") or "")
            rec.authors = [a["author"]["display_name"] for a in w.get("authorships", [])
                           if a.get("author", {}).get("display_name")]
            rec.year = str(w.get("publication_year") or "")
            loc = w.get("primary_location") or {}
            src = loc.get("source") or {}
            rec.journal = src.get("display_name") or ""
            rec.issn = src.get("issn_l") or ""
            bib = w.get("biblio") or {}
            rec.volume, rec.issue = bib.get("volume") or "", bib.get("issue") or ""
            rec.start_page, rec.end_page = bib.get("first_page") or "", bib.get("last_page") or ""
            rec.doi = (w.get("doi") or "").replace("https://doi.org/", "")
            rec.abstract = _inv_abstract(w.get("abstract_inverted_index"))
            rec.url = w.get("doi") or w.get("id", "")
            rec.accession = (w.get("id") or "").rsplit("/", 1)[-1]
            rec.keywords = [k["display_name"] for k in w.get("keywords", []) if k.get("display_name")]
            rec.type = type_map.get(w.get("type"), "GEN")
            records.append(rec)
        print(f"  openalex: {len(records)}/{total}", end="\r")
        if max_results and len(records) >= max_results:
            records = records[:max_results]
            break
        nxt = d["meta"].get("next_cursor")
        if not nxt:
            break
        params["cursor"] = nxt
    print()
    return records, total, "OpenAlex 'search' is relevance-based keyword search, not fielded Boolean."


def search_scopus(query, from_year, to_year, max_results):
    key = os.getenv("SCOPUS_API_KEY")
    if not key:
        raise SkipDatabase("SCOPUS_API_KEY not set")
    headers = {"X-ELS-APIKey": key, "Accept": "application/json"}
    if os.getenv("SCOPUS_INSTTOKEN"):
        headers["X-ELS-Insttoken"] = os.environ["SCOPUS_INSTTOKEN"]
    url = "https://api.elsevier.com/content/search/scopus"
    params = {"query": query, "view": "COMPLETE", "count": 25, "cursor": "*"}
    if from_year or to_year:
        params["date"] = f"{from_year or 1800}-{to_year or 2100}"
    note, records, total, first = "", [], 0, True
    while True:
        try:
            d = http_get(url, params, headers=headers, pause=0.2).json()
        except requests.HTTPError as e:
            if first and params["view"] == "COMPLETE" and e.response is not None \
                    and e.response.status_code in (400, 401, 403):
                params.update(view="STANDARD", count=200)
                note = ("COMPLETE view not permitted for this key; used STANDARD view "
                        "(first author only, no abstracts).")
                continue
            raise
        first = False
        sr = d["search-results"]
        total = int(sr.get("opensearch:totalResults", 0))
        entries = [e for e in sr.get("entry", []) if "error" not in e]
        if not entries:
            break
        for e in entries:
            rec = Record(source="Scopus")
            rec.title = _clean(e.get("dc:title", ""))
            auths = e.get("author") or []
            rec.authors = [a.get("authname", "") for a in auths if a.get("authname")] \
                or ([e["dc:creator"]] if e.get("dc:creator") else [])
            rec.year = (e.get("prism:coverDate") or "")[:4]
            rec.journal = e.get("prism:publicationName", "")
            rec.volume, rec.issue = e.get("prism:volume", ""), e.get("prism:issueIdentifier", "")
            sp, _, ep = (e.get("prism:pageRange") or "").partition("-")
            rec.start_page, rec.end_page = sp, ep
            rec.doi = e.get("prism:doi", "")
            rec.abstract = e.get("dc:description", "")
            rec.issn = e.get("prism:issn", "")
            rec.accession = (e.get("dc:identifier") or "").replace("SCOPUS_ID:", "")
            rec.keywords = [k.strip() for k in (e.get("authkeywords") or "").split("|") if k.strip()]
            rec.type = "CONF" if "conference" in (e.get("subtypeDescription") or "").lower() else "JOUR"
            for link in e.get("link", []):
                if link.get("@ref") == "scopus":
                    rec.url = link.get("@href", "")
            records.append(rec)
        print(f"  scopus: {len(records)}/{total}", end="\r")
        if max_results and len(records) >= max_results:
            records = records[:max_results]
            break
        nxt = sr.get("cursor", {}).get("@next")
        if not nxt or nxt == params["cursor"]:
            break
        params["cursor"] = nxt
    print()
    return records, total, note


def search_ieee(query, from_year, to_year, max_results):
    key = os.getenv("IEEE_API_KEY")
    if not key:
        raise SkipDatabase("IEEE_API_KEY not set")
    url = "https://ieeexploreapi.ieee.org/api/v1/search/articles"
    params = {"apikey": key, "querytext": query, "max_records": 200, "start_record": 1}
    if from_year:
        params["start_year"] = from_year
    if to_year:
        params["end_year"] = to_year
    records, total = [], 0
    while True:
        d = http_get(url, params, pause=0.3).json()
        total = int(d.get("total_records", 0))
        arts = d.get("articles", [])
        if not arts:
            break
        for a in arts:
            rec = Record(source="IEEE Xplore")
            rec.title = _clean(a.get("title", ""))
            rec.authors = [x.get("full_name", "") for x in a.get("authors", {}).get("authors", [])]
            rec.year = str(a.get("publication_year", ""))
            rec.journal = a.get("publication_title", "")
            rec.volume, rec.issue = str(a.get("volume", "") or ""), str(a.get("issue", "") or "")
            rec.start_page, rec.end_page = str(a.get("start_page", "") or ""), str(a.get("end_page", "") or "")
            rec.doi = a.get("doi", "")
            rec.abstract = a.get("abstract", "")
            rec.url = a.get("html_url", "")
            rec.issn = a.get("issn", "")
            rec.accession = str(a.get("article_number", ""))
            rec.keywords = a.get("index_terms", {}).get("author_terms", {}).get("terms", [])
            rec.type = "CONF" if "conference" in (a.get("content_type") or "").lower() else "JOUR"
            records.append(rec)
        print(f"  ieee: {len(records)}/{total}", end="\r")
        if max_results and len(records) >= max_results:
            records = records[:max_results]
            break
        params["start_record"] += 200
        if params["start_record"] > total:
            break
    print()
    return records, total, ""


ADAPTERS = {
    "pubmed": search_pubmed,
    "europepmc": search_europepmc,
    "openalex": search_openalex,
    "scopus": search_scopus,
    "ieee": search_ieee,
}

MANUAL_ONLY = {
    "embase", "cinahl", "psycinfo", "psychinfo", "webofscience", "wos", "acm",
    "proquest", "jstor", "ovid", "ebsco", "googlescholar",
}


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def interactive_inputs():
    print("Paste your search strategy on ONE line (use --query-file for multi-line):")
    query = input("> ").strip()
    print("\nSupported databases:", ", ".join(ADAPTERS))
    dbs = input("Databases (comma separated): ").replace(",", " ").split()
    fy = input("From year (optional): ").strip()
    ty = input("To year (optional): ").strip()
    return query, dbs, fy, ty



def get_ris_files(dbs, per_db_query, query, stamp, from_year, to_year, max_results, out, all_records, log):
    for db in dbs:
        q = per_db_query.get(db, query)
        entry = {"database": db, "query": q, "run_at": stamp,
                 "from_year": from_year, "to_year": to_year,
                 "reported_hits": None, "retrieved": 0, "file": "", "note": ""}
        print(f"\n[{db}]")
        if db in MANUAL_ONLY:
            entry["note"] = ("No public search API. Run the search in the platform and export RIS "
                             "manually (or use the vendor's licensed API if your library has one).")
            print("  skipped:", entry["note"])
        elif db not in ADAPTERS:
            entry["note"] = f"Unknown database. Supported: {', '.join(ADAPTERS)}"
            print("  skipped:", entry["note"])
        else:
            try:
                recs, total, note = ADAPTERS[db](q, from_year, to_year, max_results)
                path = out / f"{db}.ris"
                write_ris(recs, path)
                all_records.extend(recs)
                entry.update(reported_hits=total, retrieved=len(recs), file=str(path), note=note)
                print(f"  {len(recs)} records -> {path}")
            except SkipDatabase as e:
                entry["note"] = f"Skipped: {e}"
                print("  skipped:", e)
            except Exception as e:  # keep going with the other databases
                entry["note"] = f"ERROR: {e}"
                print("  error:", e)
        log.append(entry)

    if all_records:
        unique = dedupe(all_records)
        write_ris(unique, out / "combined_deduplicated.ris")
        print(f"\nCombined: {len(all_records)} records, {len(unique)} after de-duplication "
              f"-> {out / 'combined_deduplicated.ris'}")

    (out / "search_log.json").write_text(json.dumps(log, indent=2, ensure_ascii=False), encoding="utf-8")
    with open(out / "search_log.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(log[0].keys()))
        w.writeheader()
        w.writerows(log)
    print(f"Search log -> {out / 'search_log.csv'}")
    return all_records

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--query")
    ap.add_argument("--query-file", help="text file containing the search strategy")
    ap.add_argument("--databases", nargs="+")
    ap.add_argument("--config", help="JSON config (see docstring)")
    ap.add_argument("--from-year")
    ap.add_argument("--to-year")
    ap.add_argument("--max-results", type=int, default=0, help="per database; 0 = everything")
    ap.add_argument("--out", default="search_results")
    args = ap.parse_args()

    cfg = {}
    if args.config:
        cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))

    query = args.query or cfg.get("query")
    if args.query_file:
        query = " ".join(Path(args.query_file).read_text(encoding="utf-8").split())
    dbs = args.databases or cfg.get("databases")
    from_year = args.from_year or (str(cfg["from_year"]) if cfg.get("from_year") else "")
    to_year = args.to_year or (str(cfg["to_year"]) if cfg.get("to_year") else "")
    max_results = args.max_results or cfg.get("max_results", 0)
    per_db_query = {k.lower(): v for k, v in cfg.get("queries", {}).items()}

    if not (query or per_db_query) or not dbs:
        query, dbs, from_year, to_year = interactive_inputs()

    dbs = [d.lower().replace(" ", "").replace("_", "").replace("-", "") for d in dbs]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now().strftime("%Y-%m-%d %H:%M")

    log, all_records = [], []
    ris_files = get_ris_files(dbs, per_db_query, query, stamp, from_year, to_year, max_results, out, all_records, log)

    gemini_script = Path("screen.py")
    prompt_template = (
        "Evaluate this screening title for relevance to peer support for informal caregivers. "
        "Reply with RELEVANT, MAYBE, or EXCLUDE and a one-sentence reason.\n\nTitle: {title}"
    )

    ris_files = sorted(out.glob("*.ris"))
    for ris_file in ris_files:
        entries = parse_ris_entries(ris_file)
        print(f"\nProcessing {len(entries)} entries from {ris_file.name}...")
        for idx, entry in enumerate(entries, start=1):
            title = entry.get("TI", "").strip()
            if not title:
                print(f"  [{ris_file.name} #{idx}] skipped (no TI field)")
                continue
            prompt = prompt_template.format(title=title)
            try:
                reply = call_gemini_script(gemini_script, prompt)
                print(f"  [{ris_file.name} #{idx}] {title}\n    -> {reply}")
            except Exception as e:  # noqa: BLE001
                print(f"  [{ris_file.name} #{idx}] ERROR on '{title}': {e}", file=sys.stderr)
            time.sleep(5)  # gentle pacing for free-tier rate limits


if __name__ == "__main__":
    main()
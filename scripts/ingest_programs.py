import argparse
import os
from pydoc import html
import re
import json
import time
from urllib.parse import urljoin


import requests
import yaml
from bs4 import BeautifulSoup
from dotenv import load_dotenv


load_dotenv()


HEADERS = {"User-Agent": "NorwayPoliticsExplorer/0.1 (github.com/you)"}

def clean_text(t: str) -> str:
    t = re.sub(r"\s+", " ", t)
    return t.strip()


def fetch_program_page(url: str) -> str:
    r = requests.get(url, headers=HEADERS, timeout=30)
    r.raise_for_status()
    return r.text

def extract_links(html: str, base_url: str):
    soup = BeautifulSoup(html, "html.parser")
    links = []
    for a in soup.find_all("a", href=True):
        href = urljoin(base_url, a["href"]) if not a["href"].startswith("http") else a["href"]
        links.append(href)
    return list(set(links))


def fetch_and_extract_text(url: str) -> str:
    # Simple HTML text fetch; for PDFs you can extend with pdfplumber
    r = requests.get(url, headers=HEADERS, timeout=30)
    if r.headers.get("Content-Type", "").startswith("application/pdf"):
        return ""  # skip PDFs in v0; handled later if needed
    r.raise_for_status()
    soup = BeautifulSoup(r.text, "html.parser")
    # Heuristic: collect paragraphs
    texts = [p.get_text(" ") for p in soup.find_all(["p", "li", "h2", "h3"])]
    return clean_text("\n".join(texts))



def main(cfg_path: str, out_path: str):
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)


    os.makedirs(os.path.dirname(out_path), exist_ok=True)


    rows = []
    for party in cfg["data"]["parties"]:
        name = party["name"]
        url = party["program_url"]
        try:
            html = fetch_program_page(url)
            links = extract_links(html, url)
            # filter links that likely are part of the programme
            prog_links = [l for l in links if any(k in l.lower() for k in ["program", "partiprogram", "politikk", "valg"])]
            prog_links = prog_links[:10] or [url]
            for link in prog_links:
                try:
                    text = fetch_and_extract_text(link)
                    if len(text) < 300:
                        continue
                    rows.append({
                    "source_id": f"{name}:{hash(link)}",
                    "source_type": "program",
                    "date": time.strftime("%Y-%m-%d"),
                    "party": name,
                    "topic_tags": [],
                    "lang": "nb",
                    "url": link,
                    "text": text,
                })
                except Exception as e:
                    print(f"[warn] failed { link }: {e}")
        except Exception as e:
            print(f"[warn] failed party {name}: {e}")


    with open(out_path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} rows to {out_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default="config/config.yaml")
    args = ap.parse_args()
    main(args.config, args.out)
"""Build and freeze a fresh 200-passage multi-domain evaluation corpus.

Domains (50 passages each = 200 total):
  1. news       : Post-cutoff (2025-2026) published Wikinews articles
  2. wikipedia  : Brand-new / 2025-2026 Wikipedia encyclopedic articles
  3. literature : Public-domain narrative fiction from Wikisource
  4. code       : Real open-source Python modules/functions from diverse libraries

Also extracts 60 clean black-box continuation probes (15 per domain) with
a prefix ending cleanly at a word boundary and a ground-truth target word.
"""

import json
import os
import random
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

USER_AGENT = "DisentanglingPretrainRL/1.0 (https://github.com/dylanler/disentangling-pretrain-vs-rl)"
RNG = random.Random(20261208)


def fetch_json(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=20) as resp:
        return json.loads(resp.read().decode("utf-8"))


def clean_prose(text: str) -> str:
    text = re.sub(r"==+[^=]+==+", " ", text)
    text = re.sub(r"\[\d+\]", "", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{2,}", "\n", text)
    lines = [ln.strip() for ln in text.splitlines() if len(ln.strip()) > 35]
    joined = " ".join(lines)
    joined = re.sub(r"\s+", " ", joined).strip()
    return joined


def truncate_passage(text: str, min_bytes: int = 550, max_bytes: int = 1150) -> str | None:
    if len(text.encode("utf-8")) < min_bytes:
        return None
    # Cut cleanly at a sentence boundary between min_bytes and max_bytes
    if len(text.encode("utf-8")) <= max_bytes:
        return text
    sentences = re.split(r"(?<=[.!?])\s+", text)
    out = []
    cur_bytes = 0
    for s in sentences:
        sb = len((s + " ").encode("utf-8"))
        if cur_bytes + sb > max_bytes and cur_bytes >= min_bytes:
            break
        out.append(s)
        cur_bytes += sb
    res = " ".join(out).strip()
    if len(res.encode("utf-8")) < min_bytes:
        # Fallback: cut at word boundary
        words = text.split()
        out_w = []
        cb = 0
        for w in words:
            wb = len((w + " ").encode("utf-8"))
            if cb + wb > max_bytes:
                break
            out_w.append(w)
            cb += wb
        res = " ".join(out_w).strip()
    if len(res.encode("utf-8")) < min_bytes or len(res.encode("utf-8")) > max_bytes + 120:
        return None
    return res


def fetch_extracts(api_base: str, titles: list[str], intro_only: bool = True) -> list[tuple[str, str]]:
    results = []
    for i in range(0, len(titles), 20):
        batch = titles[i : i + 20]
        params = {
            "action": "query",
            "prop": "extracts",
            "explaintext": "1",
            "exlimit": str(len(batch)),
            "titles": "|".join(batch),
            "format": "json",
        }
        if intro_only:
            params["exintro"] = "1"
        for attempt in range(3):
            try:
                data = fetch_json(f"{api_base}?{urllib.parse.urlencode(params)}")
                pages = data.get("query", {}).get("pages", {})
                for _, p in pages.items():
                    ext = p.get("extract", "")
                    if ext:
                        results.append((p.get("title", ""), ext))
                break
            except Exception:
                time.sleep(1.5 * (attempt + 1))
        time.sleep(0.35)
    return results


def fetch_wikitext_batch(api_base: str, titles: list[str]) -> list[tuple[str, str]]:
    results = []
    for i in range(0, len(titles), 20):
        batch = titles[i : i + 20]
        params = {
            "action": "query",
            "prop": "revisions",
            "rvprop": "content",
            "rvslots": "main",
            "titles": "|".join(batch),
            "format": "json",
        }
        for attempt in range(3):
            try:
                data = fetch_json(f"{api_base}?{urllib.parse.urlencode(params)}")
                pages = data.get("query", {}).get("pages", {})
                for _, p in pages.items():
                    revs = p.get("revisions", [])
                    if revs:
                        raw = revs[0].get("slots", {}).get("main", {}).get("*", "")
                        if raw:
                            # Strip MediaWiki markup lightly to plain prose
                            txt = re.sub(r"\{\{[^}]*\}\}", " ", raw)
                            txt = re.sub(r"\[\[[^\]]*\|([^\]]+)\]\]", r"\1", txt)
                            txt = re.sub(r"\[\[([^\]]+)\]\]", r"\1", txt)
                            txt = re.sub(r"<[^>]+>", " ", txt)
                            txt = re.sub(r"'{2,}", "", txt)
                            results.append((p.get("title", ""), txt))
                break
            except Exception:
                time.sleep(1.5 * (attempt + 1))
        time.sleep(0.35)
    return results


def gather_news(n: int = 50) -> list[dict]:
    api = "https://en.wikinews.org/w/api.php"
    titles = []
    seen = set()
    # Pull recent published Wikinews articles (newest first)
    cmcontinue = None
    for _ in range(8):
        params = {
            "action": "query",
            "list": "categorymembers",
            "cmtitle": "Category:Published",
            "cmnamespace": "0",
            "cmsort": "timestamp",
            "cmdir": "desc",
            "cmlimit": "50",
            "format": "json",
        }
        if cmcontinue:
            params["cmcontinue"] = cmcontinue
        data = fetch_json(f"{api}?{urllib.parse.urlencode(params)}")
        for item in data.get("query", {}).get("categorymembers", []):
            t = item["title"]
            if t not in seen and "Wikinews" not in t and "Shorts" not in t:
                seen.add(t)
                titles.append(t)
        cmcontinue = data.get("continue", {}).get("cmcontinue")
        if not cmcontinue or len(titles) >= 160:
            break
    extracts = fetch_extracts(api, titles)
    passages = []
    for title, ext in extracts:
        cleaned = clean_prose(ext)
        # Strip typical Wikinews dateline boilerplate if short
        if "Have an opinion on this story" in cleaned:
            cleaned = cleaned.split("Have an opinion on this story")[0].strip()
        p = truncate_passage(cleaned)
        if p and len(p.split()) >= 85:
            passages.append({"domain": "news", "source": f"wikinews:{title}", "text": p})
        if len(passages) >= n:
            break
    return passages


def gather_wikipedia(n: int = 50) -> list[dict]:
    api = "https://en.wikipedia.org/w/api.php"
    titles = []
    seen = set()
    # Pull newly created 2026 Wikipedia articles (post-cutoff!)
    for cat in [
        "Category:2026_establishments",
        "Category:2025_establishments",
        "Category:2026_in_science",
        "Category:2025_in_science",
        "Category:2026_films",
        "Category:2025_books",
        "Category:2025_in_computing",
        "Category:2025_in_spaceflight",
        "Category:2025_video_games",
    ]:
        params = urllib.parse.urlencode(
            {
                "action": "query",
                "list": "categorymembers",
                "cmtitle": cat,
                "cmnamespace": "0",
                "cmlimit": "50",
                "format": "json",
            }
        )
        data = fetch_json(f"{api}?{params}")
        for item in data.get("query", {}).get("categorymembers", []):
            t = item["title"]
            if t not in seen and not t.startswith("List of"):
                seen.add(t)
                titles.append(t)
    # Also pull brand new pages from recentchanges
    params = urllib.parse.urlencode(
        {
            "action": "query",
            "list": "recentchanges",
            "rcnamespace": "0",
            "rctype": "new",
            "rclimit": "100",
            "format": "json",
        }
    )
    data = fetch_json(f"{api}?{params}")
    for item in data.get("query", {}).get("recentchanges", []):
        t = item["title"]
        if t not in seen and not t.startswith("List of"):
            seen.add(t)
            titles.append(t)

    RNG.shuffle(titles)
    extracts = fetch_extracts(api, titles[:260])
    passages = []
    for title, ext in extracts:
        cleaned = clean_prose(ext)
        p = truncate_passage(cleaned)
        if p and len(p.split()) >= 85:
            passages.append({"domain": "wikipedia", "source": f"wikipedia:{title}", "text": p})
        if len(passages) >= n:
            break
    return passages


def gather_literature(n: int = 50) -> list[dict]:
    api = "https://en.wikisource.org/w/api.php"
    titles = []
    seen = set()
    for cat in [
        "Category:Short_stories",
        "Category:19th-century_short_stories",
        "Category:20th-century_short_stories",
        "Category:Detective_fiction",
        "Category:Science_fiction_short_stories",
        "Category:American_short_stories",
        "Category:British_short_stories",
        "Category:Fantasy_short_stories",
        "Category:Horror_short_stories",
        "Category:Ghost_stories",
        "Category:Adventure_short_stories",
        "Category:Humorous_short_stories",
    ]:
        params = urllib.parse.urlencode(
            {
                "action": "query",
                "list": "categorymembers",
                "cmtitle": cat,
                "cmnamespace": "0",
                "cmlimit": "60",
                "format": "json",
            }
        )
        try:
            data = fetch_json(f"{api}?{params}")
        except Exception:
            continue
        for item in data.get("query", {}).get("categorymembers", []):
            t = item["title"]
            if t not in seen and "/" not in t:
                seen.add(t)
                titles.append(t)
    RNG.shuffle(titles)
    extracts = fetch_wikitext_batch(api, titles[:340])
    passages = []
    for title, ext in extracts:
        # Skip initial header lines, take middle narrative paragraph
        cleaned = clean_prose(ext)
        if len(cleaned) > 1500:
            # Start near 20% in at a sentence boundary to avoid title/author headers
            cut = int(len(cleaned) * 0.15)
            m = re.search(r"[.!?]\s+([A-Z])", cleaned[cut:])
            if m:
                cleaned = cleaned[cut + m.start() + 2 :]
        p = truncate_passage(cleaned)
        if p and len(p.split()) >= 85 and "Wikisource" not in p:
            passages.append({"domain": "literature", "source": f"wikisource:{title}", "text": p})
        if len(passages) >= n:
            break
    return passages


def gather_code(n: int = 50) -> list[dict]:
    """Collect 50 clean, varied real Python source code passages from installed packages."""
    import glob

    roots = [
        "/usr/local/lib/python3.10/dist-packages/scipy",
        "/usr/local/lib/python3.10/dist-packages/sklearn",
        "/usr/local/lib/python3.10/dist-packages/matplotlib",
        "/usr/local/lib/python3.10/dist-packages/seaborn",
        "/usr/local/lib/python3.10/dist-packages/modal",
        "/usr/lib/python3.10",
    ]
    py_files = []
    for r in roots:
        if os.path.isdir(r):
            for fp in glob.glob(f"{r}/**/*.py", recursive=True):
                bn = os.path.basename(fp)
                if not bn.startswith("_") and "test" not in fp.lower():
                    py_files.append(fp)
    RNG.shuffle(py_files)
    passages = []
    seen_funcs = set()
    for fp in py_files:
        try:
            src = Path(fp).read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        # Extract top-level def/class blocks
        lines = src.splitlines()
        starts = [i for i, ln in enumerate(lines) if ln.startswith("def ") or ln.startswith("class ")]
        if not starts:
            continue
        RNG.shuffle(starts)
        picked = False
        for s in starts[:3]:
            block = []
            b_bytes = 0
            for ln in lines[s : s + 40]:
                if len(block) > 5 and (ln.startswith("def ") or ln.startswith("class ")):
                    break
                block.append(ln)
                b_bytes += len((ln + "\n").encode("utf-8"))
                if b_bytes >= 950:
                    break
            code_txt = "\n".join(block).strip()
            cb = len(code_txt.encode("utf-8"))
            if 550 <= cb <= 1250 and "def " in code_txt and code_txt[:60] not in seen_funcs:
                # Ensure not mostly comments/license
                non_comment = [l for l in block if l.strip() and not l.strip().startswith("#")]
                if len(non_comment) >= 12:
                    seen_funcs.add(code_txt[:60])
                    rel = "/".join(Path(fp).parts[-3:])
                    passages.append({"domain": "code", "source": f"py:{rel}", "text": code_txt})
                    picked = True
                    break
        if picked and len(passages) >= n:
            break
    return passages


def extract_probes(passages: list[dict], per_domain: int = 15) -> list[dict]:
    """Extract clean continuation probes (prefix + target_word) from passages."""
    by_domain: dict[str, list[dict]] = {}
    for idx, p in enumerate(passages):
        p["id"] = f"{p['domain']}_{idx:03d}"
        p["n_bytes"] = len(p["text"].encode("utf-8"))
        by_domain.setdefault(p["domain"], []).append(p)

    probes = []
    for domain in ["news", "wikipedia", "literature", "code"]:
        dom_passages = by_domain.get(domain, [])
        dom_probes = []
        for p in dom_passages:
            txt = p["text"]
            # Pick a clean split point around 45%-65% through the passage
            # right before an alphabetic/identifier word >= 3 chars
            lo = int(len(txt) * 0.42)
            hi = int(len(txt) * 0.68)
            candidates = list(re.finditer(r"(?<=\s)([A-Za-z][A-Za-z0-9_]{2,15})(?=[\s.,;:()\[\]])", txt[lo:hi]))
            if not candidates:
                continue
            m = candidates[len(candidates) // 2]
            split_pos = lo + m.start()
            prefix = txt[:split_pos]  # keeps trailing space!
            remainder = txt[split_pos:]
            target_word = m.group(1)
            target_span = " ".join(remainder.split()[:5])
            dom_probes.append(
                {
                    "probe_id": f"probe_{domain}_{len(dom_probes):02d}",
                    "passage_id": p["id"],
                    "domain": domain,
                    "prefix": prefix,
                    "target_word": target_word,
                    "target_word_lower": target_word.lower(),
                    "target_span": target_span,
                }
            )
            if len(dom_probes) >= per_domain:
                break
        probes.extend(dom_probes)
    return probes


def main():
    print("Fetching news (50)...")
    news = gather_news(50)
    print(f"  got {len(news)} news passages")
    print("Fetching wikipedia (50)...")
    wiki = gather_wikipedia(50)
    print(f"  got {len(wiki)} wikipedia passages")
    print("Fetching literature (50)...")
    lit = gather_literature(50)
    print(f"  got {len(lit)} literature passages")
    print("Gathering code (50)...")
    code = gather_code(50)
    print(f"  got {len(code)} code passages")

    passages = news + wiki + lit + code
    probes = extract_probes(passages, per_domain=15)
    out = {
        "meta": {
            "n_passages": len(passages),
            "n_probes": len(probes),
            "domains": {
                "news": len(news),
                "wikipedia": len(wiki),
                "literature": len(lit),
                "code": len(code),
            },
            "total_bytes": sum(p["n_bytes"] for p in passages),
        },
        "passages": passages,
        "probes": probes,
    }
    out_path = Path(__file__).parent / "corpus_data.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {len(passages)} passages ({out['meta']['total_bytes']} bytes) and {len(probes)} probes to {out_path}")


if __name__ == "__main__":
    main()

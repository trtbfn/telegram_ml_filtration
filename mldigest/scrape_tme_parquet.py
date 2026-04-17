# -*- coding: utf-8 -*-
"""
Async Telegram web scraper (bulk /s/<channel>) with aggressive concurrency.
Saves to Parquet (fastparquet + zstd). No pyarrow.

Usage:
  python scrape_tme_parquet.py --out tme_parquet --max-concurrency 24 --per-host 24 --jitter-ms 10 60

Requirements (see requirements.txt):
  pip install -r requirements.txt
"""
import asyncio
import random
import re
import time
import uuid
import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import httpx
import orjson
import pandas as pd
from selectolax.parser import HTMLParser

# Default channel list (can be overridden with --channels-file)
DEFAULT_CHANNELS = [
 'lovedeathtransformers','grokaem_seby','quant_prune_distill','toshoseti',
 'gonzo_ML','nn_for_science','data_secrets','ai_machinelearning_big_data',
 'llm_under_hood','blog_toxa','timeforcv','den4ikresearch','gonzo_ML_podcasts',
 'rybolos_channel','seeallochnaya','evidencespace','bminaiev_blog','redrecsys',
 'jdata_blog','cryptovalerii','dl_stories','abacabadabacaba404',
 'applied_scientist_blog','postpostresearch','sb_ai_lab','causal_channel',
 'nadlskom','partially_unsupervised','abstractDL','max_dot_sh','maia_llm',
 'embodied_ai_rc','reliable_ml','fminxyz','rndcv_team','researchoshnaya',
 'girlinds','botka_chronics','izolenta_mebiusa','dl_paper_reviews',
 'artificial_stupid','datafunk','qdiag','evilfreelancer','black_samorez_channel',
 'o_fundamentalnom','ai_arseny_ivanov','mlball_days','nlpwanderer','mlphys',
 'neurohive','neural_cat','dimension_ai','def_model_train','tech_priestess',
 'ai_panov','rectal_activation','c0mmit','dealerAI','AIexTime',
 'mashin_learning_tv','rizzearch','senior_augur','complete_ai',
 'epsiloncorrect','adel_and_ml','yet_another_mle','knowledge_accumulator',
 'inforetriever','ml4value','stuffyNLP','MLunderhood','AGI_and_RL','nygmadiaries'
]

# Export channels with @ prefix for use in other modules
CHANNELS = [f"@{ch}" if not ch.startswith("@") else ch for ch in DEFAULT_CHANNELS]

@dataclass
class PostRow:
    channel: str
    post_id: int
    post_url: str
    dt_utc: Optional[str]  # ISO string as-is; normalize later if нужно
    views: Optional[int]
    reactions_json: str
    content_html: str

@dataclass
class ReactRow:
    channel: str
    post_id: int
    reaction: str
    count: Optional[int]

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("tme_parquet"),
                    help="Output directory (will contain posts/ and reactions/)")
    ap.add_argument("--max-concurrency", type=int, default=24,
                    help="Global concurrency limit")
    ap.add_argument("--per-host", type=int, default=24,
                    help="Per-host semaphore limit")
    ap.add_argument("--jitter-ms", nargs=2, type=int, default=[10, 60],
                    help="Min/Max jitter (ms) between page requests for a channel")
    ap.add_argument("--chunk-posts", type=int, default=1000,
                    help="Flush to parquet after this many posts")
    ap.add_argument("--chunk-reacts", type=int, default=5000,
                    help="Flush to parquet after this many reaction rows")
    ap.add_argument("--ban-window", type=int, default=120,
                    help="Seconds window to detect too many 429/403")
    ap.add_argument("--ban-threshold", type=int, default=40,
                    help="If errors in window exceed this number, mark BAN SUSPECTED")
    ap.add_argument("--channels-file", type=Path, default=None,
                    help="Optional newline-separated list of channels (overrides built-in list)")
    ap.add_argument("--limit-channels", type=int, default=None,
                    help="Use only first N channels (for testing)")
    ap.add_argument("--start-before", type=int, default=None,
                    help="Start pagination from this post id (older). Useful to resume")
    ap.add_argument("--headers-user-agent", type=str,
                    default=("Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                             "(KHTML, like Gecko) Chrome/124 Safari/537.36"))

    return ap.parse_args()

def load_channels(args) -> List[str]:
    if args.channels_file and args.channels_file.exists():
        chans = [line.strip() for line in args.channels_file.read_text(encoding="utf-8").splitlines()]
        chans = [c for c in chans if c]
    else:
        chans = list(DEFAULT_CHANNELS)
    if args.limit_channels:
        chans = chans[:args.limit_channels]
    return chans

def norm_count(s: str) -> Optional[int]:
    if not s:
        return None
    s = s.strip().upper().replace(" ", "")
    m = re.match(r"^([0-9]+(?:\.[0-9]+)?)([KM]?)$", s)
    if not m:
        return None
    val = float(m.group(1))
    suf = m.group(2)
    if suf == "K":
        val *= 1_000
    elif suf == "M":
        val *= 1_000_000
    return int(val)

def is_forwarded(wrap_node) -> bool:
    msg = wrap_node.css_first(".tgme_widget_message")
    if msg and "forwarded" in (msg.attributes.get("class") or ""):
        return True
    auth = wrap_node.css_first(".tgme_widget_message_author")
    if auth:
        t = auth.text().lower()
        if ("forwarded from" in t) or ("переслано из" in t) or ("пересланное из" in t):
            return True
    return False

def parse_reactions(wrap_node) -> Dict[str, int]:
    out = {}
    for r in wrap_node.css(".tgme_widget_message_reactions .tgme_reaction"):
        raw = r.text(separator=" ", strip=True)
        m = re.search(r"(\d[\d\.KkMm]*)\s*$", raw)
        count = norm_count(m.group(1)) if m else None
        name = raw[:m.start()].strip() if m else raw
        if not name:
            emo = r.css_first("i.emoji")
            if emo:
                name = emo.text(strip=True)
        if name:
            out[name] = 0 if count is None else int(count)
    return out

def extract_posts(doc: HTMLParser, channel: str) -> Tuple[List[PostRow], List[ReactRow], Optional[int]]:
    posts: List[PostRow] = []
    reacts: List[ReactRow] = []
    min_id = None

    for wrap in doc.css(".tgme_widget_message_wrap"):
        msg = wrap.css_first(".tgme_widget_message")
        if not msg:
            continue

        dp = msg.attributes.get("data-post") or ""
        if "/" in dp:
            _, sid = dp.rsplit("/", 1)
        else:
            sid = dp.strip()
        if not sid.isdigit():
            link = wrap.css_first(".tgme_widget_message_date a")
            if link and link.attributes.get("href"):
                m = re.search(r"/(\d+)$", link.attributes["href"])
                sid = m.group(1) if m else None
        if not sid or not sid.isdigit():
            continue
        post_id = int(sid)
        if post_id < 2:   # start from 2 as requested
            continue
        if min_id is None or post_id < min_id:
            min_id = post_id

        if is_forwarded(wrap):
            continue

        body = wrap.css_first(".tgme_widget_message_text")
        content_html = body.html if body else ""

        t = wrap.css_first(".tgme_widget_message_date time")
        dt_iso = t.attributes.get("datetime") if t else None

        v = wrap.css_first(".tgme_widget_message_views")
        views = norm_count(v.text(strip=True)) if v else None

        rxs = parse_reactions(wrap)

        posts.append(PostRow(
            channel=channel,
            post_id=post_id,
            post_url=f"https://t.me/{channel}/{post_id}",
            dt_utc=dt_iso,
            views=views,
            reactions_json=orjson.dumps(rxs).decode("utf-8"),
            content_html=content_html
        ))

        for name, cnt in rxs.items():
            reacts.append(ReactRow(channel=channel, post_id=post_id, reaction=name, count=cnt))

    return posts, reacts, min_id

def posts_df_from_buf(buf: List[PostRow]) -> pd.DataFrame:
    if not buf:
        return pd.DataFrame()
    df = pd.DataFrame([{
        "channel": x.channel,
        "post_id": x.post_id,
        "post_url": x.post_url,
        "dt_utc": x.dt_utc,
        "views": x.views,
        "reactions_json": x.reactions_json,
        "content_html": x.content_html,
    } for x in buf])
    df["views"] = df["views"].astype("Int32")
    df["channel"] = df["channel"].astype("category")
    return df

def reacts_df_from_buf(buf: List[ReactRow]) -> pd.DataFrame:
    if not buf:
        return pd.DataFrame()
    df = pd.DataFrame([{
        "channel": x.channel,
        "post_id": x.post_id,
        "reaction": x.reaction,
        "count": x.count,
    } for x in buf])
    df["count"] = df["count"].astype("Int32")
    df["channel"] = df["channel"].astype("category")
    df["reaction"] = df["reaction"].astype("category")
    return df

def write_parquet(df: pd.DataFrame, out_path: Path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False, engine="fastparquet", compression="zstd")

class BanWindow:
    def __init__(self, window_seconds: int, threshold: int):
        self.win = window_seconds
        self.th = threshold
        self.events: List[float] = []

    def hit(self):
        from time import time as _t
        now = _t()
        self.events.append(now)
        self._trim(now)

    def suspected(self) -> bool:
        from time import time as _t
        now = _t()
        self._trim(now)
        return len(self.events) >= self.th

    def _trim(self, now: float):
        while self.events and (now - self.events[0]) > self.win:
            self.events.pop(0)

async def fetch_page(client: httpx.AsyncClient, url: str, host_sem: asyncio.Semaphore,
                     global_sem: asyncio.Semaphore, headers: dict,
                     banw: BanWindow) -> Optional[str]:
    for attempt in range(3):
        try:
            async with global_sem, host_sem:
                r = await client.get(url, headers=headers)
            if r.status_code == 200 and r.text:
                return r.text
            if r.status_code in (429, 403, 503):
                banw.hit()
                await asyncio.sleep(0.5 * (attempt + 1))
            else:
                await asyncio.sleep(0.1)
        except Exception:
            await asyncio.sleep(0.2 * (attempt + 1))
    return None

async def crawl_channel(client: httpx.AsyncClient, channel: str,
                        posts_buf: List[PostRow], reacts_buf: List[ReactRow],
                        write_cb, jitter_ms: Tuple[int, int],
                        host_sem: asyncio.Semaphore, global_sem: asyncio.Semaphore,
                        headers: dict, banw: BanWindow, start_before: Optional[int] = None):
    before: Optional[int] = start_before
    total_new = 0
    while True:
        url = f"https://t.me/s/{channel}" + (f"?before={before}" if before else "")
        html = await fetch_page(client, url, host_sem, global_sem, headers, banw)
        if not html:
            break
        doc = HTMLParser(html)
        posts, reacts, min_id = extract_posts(doc, channel)

        added = 0
        posts_sorted = sorted(posts, key=lambda x: x.post_id)
        for p in posts_sorted:
            posts_buf.append(p)
            added += 1
        reacts_buf.extend(reacts)
        total_new += added

        if len(posts_buf) >= args.chunk_posts or len(reacts_buf) >= args.chunk_reacts:
            await write_cb(posts_buf, reacts_buf)

        if not min_id:
            break
        nxt = min_id - 1
        if before is not None and nxt >= before:
            break
        before = nxt

        await asyncio.sleep(random.uniform(jitter_ms[0], jitter_ms[1]) / 1000.0)

        if banw.suspected():
            print(f"[{channel}] BAN SUSPECTED — too many 429/403 in last {args.ban_window}s")
            break

    return total_new

async def write_chunks(posts_buf: List[PostRow], reacts_buf: List[ReactRow], out_dir: Path):
    ts = time.strftime("%Y%m%d_%H%M%S")
    uid = uuid.uuid4().hex[:8]

    if posts_buf:
        dfp = posts_df_from_buf(posts_buf)
        if not dfp.empty:
            outp = out_dir / "posts" / f"posts_{ts}_{uid}.parquet"
            write_parquet(dfp, outp)
            print(f"[WRITE] {len(dfp)} posts -> {outp}")
        posts_buf.clear()

    if reacts_buf:
        dfr = reacts_df_from_buf(reacts_buf)
        if not dfr.empty:
            outr = out_dir / "reactions" / f"reactions_{ts}_{uid}.parquet"
            write_parquet(dfr, outr)
            print(f"[WRITE] {len(dfr)} reacts -> {outr}")
        reacts_buf.clear()

async def main(args):
    out_dir: Path = args.out
    (out_dir / "posts").mkdir(parents=True, exist_ok=True)
    (out_dir / "reactions").mkdir(parents=True, exist_ok=True)

    channels = load_channels(args)
    print(f"Channels: {len(channels)}")

    limits = httpx.Limits(max_keepalive_connections=args.max_concurrency,
                          max_connections=args.max_concurrency)
    timeout = httpx.Timeout(12.0, connect=6.0)
    headers = {
        "user-agent": args.headers_user_agent,
        "accept-encoding": "br, gzip, deflate",
    }
    banw = BanWindow(args.ban_window, args.ban_threshold)
    host_sem = asyncio.Semaphore(args.per_host)
    global_sem = asyncio.Semaphore(args.max_concurrency)

    async with httpx.AsyncClient(http2=True, timeout=timeout, limits=limits) as client:
        posts_buf: List[PostRow] = []
        reacts_buf: List[ReactRow] = []

        async def writer_cb(pbuf, rbuf):
            await write_chunks(pbuf, rbuf, out_dir)

        tasks = [crawl_channel(client, ch, posts_buf, reacts_buf, writer_cb,
                               tuple(args.jitter_ms), host_sem, global_sem,
                               headers, banw, start_before=args.start_before)
                 for ch in channels]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        await write_chunks(posts_buf, reacts_buf, out_dir)

        total = 0
        for ch, res in zip(channels, results):
            if isinstance(res, Exception):
                print(f"[ERR] {ch}: {res}")
            else:
                total += res or 0
        print(f"Done. Total new posts ~ {total}")
        if banw.suspected():
            print(f"BAN SUSPECTED during run")

if __name__ == "__main__":
    args = parse_args()
    asyncio.run(main(args))

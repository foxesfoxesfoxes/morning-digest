import datetime as dt
import html
import json
import os
import re
import time
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import feedparser
import requests

TOPICS = [
    "US News",
    "UK News",
    "Global News",
    "Economy",
    "AI News",
    "Cybersecurity",
    "Tech",
]

LOOKBACK_HOURS = 36
MAX_ITEMS_PER_TOPIC = 8
GEMINI_MODEL = "gemini-3.5-flash-lite"


def entry_timestamp(entry: Any) -> float | None:
    for attr in ("published_parsed", "updated_parsed"):
        parsed = getattr(entry, attr, None)
        if parsed:
            return time.mktime(parsed)
    return None


def fetch_topic_items(feed_urls: list[str], cutoff_ts: float) -> list[dict[str, str]]:
    items: list[dict[str, str]] = []
    seen_links: set[str] = set()

    for url in feed_urls:
        feed = feedparser.parse(url)
        feed_title = (feed.feed.get("title") or url).strip()

        for entry in feed.entries[:25]:
            link = (entry.get("link") or "").strip()
            title = re.sub(r"\s+", " ", (entry.get("title") or "").strip())
            if not link or not title or link in seen_links:
                continue

            ts = entry_timestamp(entry)
            if ts is not None and ts < cutoff_ts:
                continue

            summary = re.sub(r"<[^>]+>", " ", entry.get("summary") or "")
            summary = re.sub(r"\s+", " ", summary).strip()[:220]

            seen_links.add(link)
            items.append(
                {
                    "title": title,
                    "link": link,
                    "source": feed_title,
                    "summary": summary,
                }
            )
            if len(items) >= MAX_ITEMS_PER_TOPIC:
                return items

    return items


def sanitize_paragraph_html(raw_html: str, allowed_urls: set[str]) -> str:
    """Allow only clean <a href="..."> links from the fetched items; strip other tags."""
    # Convert Markdown links [text](url) if the model outputs any
    text = re.sub(r"\[([^\]]+)\]\((https?://[^\s)]+)\)", r'<a href="\2">\1</a>', raw_html)

    # Extract valid <a href="...">...</a> tags into placeholders
    anchors: list[str] = []

    def stash_anchor(match: re.Match[str]) -> str:
        href = match.group(1).strip()
        label = re.sub(r"<[^>]+>", "", match.group(2)).strip()
        if href in allowed_urls and label:
            safe_href = html.escape(href, quote=True)
            safe_label = html.escape(label)
            token = f"@@ANCHOR{len(anchors)}@@"
            anchors.append(f'<a href="{safe_href}" target="_blank" rel="noopener noreferrer">{safe_label}</a>')
            return token
        return html.escape(label)

    text = re.sub(
        r'<a\s+[^>]*href=["\'](https?://[^"\']+)["\'][^>]*>(.*?)</a>',
        stash_anchor,
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )

    # Strip any remaining HTML tags and escape plain text
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    escaped = html.escape(text)

    # Restore sanitized anchor tags
    for idx, anchor_html in enumerate(anchors):
        escaped = escaped.replace(f"@@ANCHOR{idx}@@", anchor_html)

    return escaped


def generate_topic_paragraphs(
    api_key: str,
    grouped_items: dict[str, list[dict[str, str]]],
    date_label: str,
) -> dict[str, str]:
    allowed_urls = {
        item["link"]
        for items in grouped_items.values()
        for item in items
    }

    prompt = (
        f"Today is {date_label}. Using ONLY the provided RSS items for each topic, "
        "write ONE concise, informative paragraph (4-6 sentences) summarizing the main news "
        "for each of the 7 topics. Include 1-3 inline HTML links (<a href=\"...\">anchor text</a>) "
        "using ONLY exact URLs from that topic's items. Do not invent facts or URLs. "
        "If a topic has few items, summarize what is available accurately in one paragraph.\n\n"
        f"ITEMS BY TOPIC:\n{json.dumps(grouped_items, indent=2)}"
    )

    response_schema = {
        "type": "OBJECT",
        "properties": {topic: {"type": "STRING"} for topic in TOPICS},
        "required": TOPICS,
    }

    endpoint = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent"
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "responseMimeType": "application/json",
            "responseSchema": response_schema,
            "temperature": 0.3,
        },
    }

    resp = requests.post(
        endpoint,
        headers={"x-goog-api-key": api_key, "Content-Type": "application/json"},
        json=payload,
        timeout=60,
    )
    resp.raise_for_status()
    data = resp.json()

    raw_json_text = data["candidates"][0]["content"]["parts"][0]["text"]
    parsed = json.loads(raw_json_text)

    paragraphs: dict[str, str] = {}
    for topic in TOPICS:
        raw_para = parsed.get(topic, "")
        paragraphs[topic] = sanitize_paragraph_html(raw_para, allowed_urls)
    return paragraphs


def render_html(paragraphs: dict[str, str], date_label: str) -> str:
    sections_html = "\n".join(
        f"    <section>\n      <h2>{html.escape(topic)}</h2>\n      <p>{paragraphs[topic]}</p>\n    </section>"
        for topic in TOPICS
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Morning Digest — {html.escape(date_label)}</title>
  <style>
    :root {{
      color-scheme: light dark;
      --bg: #ffffff;
      --fg: #18181b;
      --muted: #52525b;
      --link: #1d4ed8;
    }}
    @media (prefers-color-scheme: dark) {{
      :root {{
        --bg: #111113;
        --fg: #f4f4f5;
        --muted: #a1a1aa;
        --link: #93c5fd;
      }}
    }}
    body {{
      margin: 0;
      padding: 2.5rem 1.25rem 4rem;
      background: var(--bg);
      color: var(--fg);
      font-family: Georgia, "Times New Roman", serif;
      line-height: 1.65;
    }}
    main {{
      max-width: 65ch;
      margin: 0 auto;
    }}
    header {{
      margin-bottom: 2rem;
    }}
    time {{
      color: var(--muted);
      font-family: system-ui, -apple-system, sans-serif;
      font-size: 0.9rem;
    }}
    section {{
      margin-bottom: 1.75rem;
    }}
    h2 {{
      margin: 0 0 0.4rem;
      font-family: system-ui, -apple-system, sans-serif;
      font-size: 1rem;
      font-weight: 600;
      letter-spacing: 0.02em;
    }}
    p {{
      margin: 0;
      font-size: 1.05rem;
    }}
    a {{
      color: var(--link);
      text-decoration: underline;
      text-underline-offset: 2px;
    }}
  </style>
</head>
<body>
  <main>
    <header>
      <time>{html.escape(date_label)}</time>
    </header>
{sections_html}
  </main>
</body>
</html>
"""


def main() -> None:
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("Missing GEMINI_API_KEY environment variable.")

    feeds_path = Path("feeds.json")
    feeds_config = json.loads(feeds_path.read_text(encoding="utf-8"))

    now_uk = dt.datetime.now(ZoneInfo("Europe/London"))
    date_label = now_uk.strftime("%A, %d %B %Y")
    cutoff_ts = (now_uk - dt.timedelta(hours=LOOKBACK_HOURS)).timestamp()

    grouped_items = {
        topic: fetch_topic_items(feeds_config.get(topic, []), cutoff_ts)
        for topic in TOPICS
    }

    paragraphs = generate_topic_paragraphs(api_key, grouped_items, date_label)
    page_html = render_html(paragraphs, date_label)
    Path("index.html").write_text(page_html, encoding="utf-8")


if __name__ == "__main__":
    main()

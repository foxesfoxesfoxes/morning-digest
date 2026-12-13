import html
import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import feedparser
import requests

GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]
MODEL_ID = "gemini-3.8-flash"
FALLBACK_MODELS = ["gemini-3.6-flash"]

FEEDS_PATH = Path("feeds.json")
OUTPUT_DIR = Path("public")
OUTPUT_HTML = OUTPUT_DIR / "index.html"

TOPICS = [
    "US News",
    "UK News",
    "Global News",
    "Economy",
    "AI News",
    "Cybersecurity",
    "Tech",
]

MAX_ITEMS_PER_FEED = 6
MAX_ITEMS_PER_TOPIC = 25
REQUEST_TIMEOUT = 15
GEMINI_TIMEOUT = 90
USER_AGENT = "MorningDigestBot/1.0 (+https://github.com)"
TRANSIENT_STATUS_CODES = {429, 500, 502, 503, 504}


def clean_text(raw: str, max_len: int = 320) -> str:
    if not raw:
        return ""
    text = re.sub(r"<[^>]+>", " ", raw)
    text = html.unescape(text)
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) > max_len:
        text = text[: max_len - 1].rsplit(" ", 1)[0] + "…"
    return text


def fetch_topic_items(feed_urls: list[str]) -> list[dict[str, str]]:
    items: list[dict[str, str]] = []
    seen_urls: set[str] = set()

    for url in feed_urls:
        try:
            resp = requests.get(
                url,
                headers={"User-Agent": USER_AGENT},
                timeout=REQUEST_TIMEOUT,
            )
            resp.raise_for_status()
            parsed = feedparser.parse(resp.content)
        except Exception as exc:
            print(f"[warn] Failed to fetch {url}: {exc}")
            continue

        for entry in parsed.entries[:MAX_ITEMS_PER_FEED]:
            link = (entry.get("link") or "").strip()
            title = clean_text(entry.get("title") or "", max_len=180)
            if not link or not title or link in seen_urls:
                continue

            summary = clean_text(
                entry.get("summary") or entry.get("description") or "",
                max_len=320,
            )
            seen_urls.add(link)
            items.append(
                {
                    "title": title,
                    "url": link,
                    "summary": summary,
                }
            )

            if len(items) >= MAX_ITEMS_PER_TOPIC:
                return items

    return items


def request_gemini_with_retries(payload: dict) -> dict:
    models_to_try = [MODEL_ID, *FALLBACK_MODELS]
    last_error = ""

    for model_name in models_to_try:
        endpoint = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{model_name}:generateContent?key={GEMINI_API_KEY}"
        )
        for attempt in range(1, 4):
            try:
                resp = requests.post(endpoint, json=payload, timeout=GEMINI_TIMEOUT)
            except requests.RequestException as exc:
                last_error = f"Gemini request error ({model_name}): {exc}"
                if attempt < 3:
                    wait_seconds = 5 * (2 ** (attempt - 1))
                    print(
                        f"[warn] {last_error} — retrying in {wait_seconds}s "
                        f"(attempt {attempt}/3)"
                    )
                    time.sleep(wait_seconds)
                    continue
                print(f"[warn] {last_error}")
                break

            if resp.ok:
                if model_name != MODEL_ID:
                    print(f"[info] Generated summaries using fallback model {model_name}")
                return resp.json()

            last_error = (
                f"Gemini API error {resp.status_code} ({model_name}): {resp.text}"
            )
            if resp.status_code in TRANSIENT_STATUS_CODES and attempt < 3:
                wait_seconds = 5 * (2 ** (attempt - 1))
                print(
                    f"[warn] {last_error} — retrying in {wait_seconds}s "
                    f"(attempt {attempt}/3)"
                )
                time.sleep(wait_seconds)
            else:
                print(f"[warn] {last_error}")
                break

    raise RuntimeError(last_error or "Gemini API failed after retries")


def generate_summaries(
    grouped_items: dict[str, list[dict[str, str]]], date_label: str
) -> dict[str, str]:
    prompt = (
        f"Today is {date_label}. Using ONLY the provided RSS items for each topic, "
        "write a thorough, informative briefing summarizing the main news for each of the 7 topics. "
        "Do not restrict yourself to a single paragraph: write as much as needed (typically 2 to 4 concise paragraphs) "
        "so major stories get proper context, key facts, and clear implications. "
        "Group related stories together logically rather than listing every headline one by one. "
        "Separate paragraphs within each topic with a blank line (\\n\\n). "
        "Do not use bullet points, markdown headings, or bold headers. "
        'Include inline HTML links (<a href="...">anchor text</a>) where helpful, '
        "using ONLY exact URLs from that topic's items. Do not invent facts or URLs. "
        "If a topic has few items, summarize what is available accurately without padding.\n\n"
        f"ITEMS BY TOPIC:\n{json.dumps(grouped_items, indent=2)}"
    )

    response_schema = {
        "type": "OBJECT",
        "properties": {topic: {"type": "STRING"} for topic in TOPICS},
        "required": TOPICS,
        "propertyOrdering": TOPICS,
    }

    payload = {
        "contents": [
            {
                "role": "user",
                "parts": [{"text": prompt}],
            }
        ],
        "generationConfig": {
            "responseMimeType": "application/json",
            "responseSchema": response_schema,
        },
    }

    data = request_gemini_with_retries(payload)
    try:
        raw_text = data["candidates"][0]["content"]["parts"][0]["text"]
    except (KeyError, IndexError) as exc:
        raise RuntimeError(f"Unexpected Gemini response structure: {data}") from exc

    parsed = json.loads(raw_text)
    result: dict[str, str] = {}
    for topic in TOPICS:
        content = (parsed.get(topic) or "").strip()
        result[topic] = content or "No major updates available from today's feeds."
    return result


def format_paragraphs(text: str) -> str:
    blocks = [block.strip() for block in text.strip().split("\n\n") if block.strip()]
    if not blocks:
        return "<p>No major updates available from today's feeds.</p>"
    return "\n      ".join(f"<p>{block}</p>" for block in blocks)


def render_html(paragraphs: dict[str, str], date_label: str) -> str:
    sections_html = "\n".join(
        f"    <section>\n      <h2>{html.escape(topic)}</h2>\n      {format_paragraphs(paragraphs[topic])}\n    </section>"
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
      font-family: ui-monospace, "Cascadia Code", "Source Code Pro", Menlo, Consolas, "DejaVu Sans Mono", monospace;
      line-height: 1.7;
    }}
    main {{
      max-width: 72ch;
      margin: 0 auto;
    }}
    header {{
      margin-bottom: 2rem;
    }}
    time {{
      color: var(--muted);
      font-size: 0.85rem;
    }}
    section {{
      margin-bottom: 2.1rem;
    }}
    h2 {{
      margin: 0 0 0.55rem;
      font-size: 0.95rem;
      font-weight: 700;
      letter-spacing: 0.03em;
    }}
    p {{
      margin: 0 0 0.85rem;
      font-size: 0.95rem;
    }}
    p:last-child {{
      margin-bottom: 0;
    }}
    a {{
      color: var(--link);
      text-decoration: underline;
      text-underline-offset: 3px;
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
    feeds_config = json.loads(FEEDS_PATH.read_text(encoding="utf-8"))
    date_label = datetime.now(timezone.utc).strftime("%A, %d %B %Y")

    grouped_items: dict[str, list[dict[str, str]]] = {}
    for topic in TOPICS:
        urls = feeds_config.get(topic, [])
        grouped_items[topic] = fetch_topic_items(urls)
        print(f"[info] {topic}: collected {len(grouped_items[topic])} items")

    summaries = generate_summaries(grouped_items, date_label)
    html_output = render_html(summaries, date_label)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_HTML.write_text(html_output, encoding="utf-8")
    print(f"[info] Wrote {OUTPUT_HTML}")


if __name__ == "__main__":
    main()

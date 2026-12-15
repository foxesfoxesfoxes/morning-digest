import html
import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import feedparser
import requests

FEEDS_FILE = Path("feeds.json")
OUTPUT_HTML = Path("digest.html")

OPENROUTER_API_KEY = os.environ["OPENROUTER_API_KEY"]
NEOCITIES_API_KEY = os.environ["NEOCITIES_API_KEY"]

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
MODELS = [
    "openrouter/free",
    "nvidia/nemotron-3.5-lightning:free",
    "google/gemma-4-31b-it:free",
    "google/gemma-4-26b-a4b-it:free",
    "particle-ai/particle-1:free",
]

DEAD_MODELS: set[str] = set()

FEED_TIMEOUT_SECONDS = 15
LLM_TIMEOUT_SECONDS = 15
TOPIC_DELAY_SECONDS = 1.5
MAX_ITEMS_PER_TOPIC = 25
RETRYABLE_STATUS_CODES = {408, 429, 500, 502, 503, 504}


def load_feeds() -> dict[str, list[str]]:
    if not FEEDS_FILE.exists():
        raise FileNotFoundError(f"Missing {FEEDS_FILE}")
    with FEEDS_FILE.open("r", encoding="utf-8") as f:
        return json.load(f)


def collect_topic_items(topic: str, urls: list[str]) -> list[dict[str, str]]:
    items: list[dict[str, str]] = []
    seen_links: set[str] = set()

    for feed_url in urls:
        try:
            resp = requests.get(
                feed_url,
                timeout=FEED_TIMEOUT_SECONDS,
                headers={"User-Agent": "MorningDigestBot/1.0"},
            )
            resp.raise_for_status()
            parsed = feedparser.parse(resp.content)
        except requests.RequestException as exc:
            print(f"[warn] {topic}: feed failed ({feed_url}): {exc}", flush=True)
            continue

        source_title = (parsed.feed.get("title") or feed_url).strip()

        for entry in parsed.entries:
            link = (entry.get("link") or "").strip()
            title = (entry.get("title") or "").strip()
            if not link or not title or link in seen_links:
                continue

            summary_raw = entry.get("summary") or entry.get("description") or ""
            summary_clean = re.sub(r"<[^>]+>", " ", summary_raw)
            summary_clean = re.sub(r"\s+", " ", summary_clean).strip()

            published = (entry.get("published") or entry.get("updated") or "").strip()

            seen_links.add(link)
            items.append(
                {
                    "title": title,
                    "link": link,
                    "source": source_title,
                    "published": published,
                    "snippet": summary_clean[:500],
                }
            )

            if len(items) >= MAX_ITEMS_PER_TOPIC:
                break
        if len(items) >= MAX_ITEMS_PER_TOPIC:
            break

    print(f"[info] {topic}: collected {len(items)} items", flush=True)
    return items


def build_prompt(topic: str, items: list[dict[str, str]]) -> str:
    allowed_urls = [item["link"] for item in items]
    articles_block = "\n".join(
        f"- Title: {item['title']}\n"
        f"  Source: {item['source']}\n"
        f"  URL: {item['link']}\n"
        f"  Snippet: {item['snippet']}"
        for item in items
    )

    return f"""You are writing a sharp, high-signal morning news briefing for the topic: "{topic}".

Summarize the 3 to 5 most significant stories from the articles below.

CRITICAL RULES:
1. NEVER mash unrelated stories into the same sentence or paragraph using fake transitions like "even as", "meanwhile", "in other news", or "amid".
2. Only group two articles together if they genuinely cover the exact same event, policy, or ongoing story. Otherwise, give each distinct story its own separate, concise paragraph (1 to 3 sentences each), separated by double newlines (\\n\\n).
3. Do NOT use bullet points, numbered lists, or markdown headings.
4. Integrate inline markdown links naturally into the prose using the format [descriptive anchor text](URL).
5. STRICT URL GROUNDING: Every single URL you include MUST be an exact, character-for-character match from the ALLOWED URLS list below. Never invent, shorten, modify, or guess URLs.
6. Write in plain, direct journalistic prose. Skip filler adverbs like "Strategically," "Significantly," or "Notably."

ALLOWED URLS:
{chr(10).join(allowed_urls)}

ARTICLES:
{articles_block}
"""



def call_openrouter_with_fallback(topic: str, prompt: str) -> str:
    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://github.com/",
        "X-Title": "Morning Digest",
    }
    last_error: Exception | None = None

    for model in MODELS:
        if model in DEAD_MODELS:
            continue

        payload: dict[str, Any] = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.3,
        }

        print(f"[info] {topic}: trying {model}...", flush=True)
        try:
            resp = requests.post(
                OPENROUTER_URL,
                headers=headers,
                json=payload,
                timeout=LLM_TIMEOUT_SECONDS,
            )
            if resp.status_code == 404:
                DEAD_MODELS.add(model)
                last_error = RuntimeError(f"{model} returned 404 Not Found")
                print(
                    f"[warn] {topic}: {model} returned 404; disabling for rest of run...",
                    flush=True,
                )
                continue

            if resp.status_code in RETRYABLE_STATUS_CODES:
                last_error = RuntimeError(f"{model} returned HTTP {resp.status_code}")
                print(
                    f"[warn] {topic}: {model} returned {resp.status_code}; "
                    f"moving to next model...",
                    flush=True,
                )
                time.sleep(1.5)
                continue

            resp.raise_for_status()
            data: dict[str, Any] = resp.json()
            choices = data.get("choices") or []
            if not choices:
                raise RuntimeError(f"No choices returned from {model}: {data}")

            content = (choices[0].get("message") or {}).get("content") or ""
            text = content.strip()
            if not text:
                raise RuntimeError(f"Empty response text from {model}")

            print(f"[info] {topic}: succeeded via {model}", flush=True)
            return text

        except requests.RequestException as exc:
            last_error = exc
            print(
                f"[warn] {topic}: {model} error ({exc}); moving to next model...",
                flush=True,
            )
            time.sleep(1.5)
        except Exception as exc:
            last_error = exc
            print(
                f"[warn] {topic}: {model} failed ({exc}); moving to next model...",
                flush=True,
            )

    raise RuntimeError(f"All OpenRouter models failed for {topic}. Last error: {last_error}")


def sanitize_and_render_paragraphs(raw_text: str, allowed_urls: set[str]) -> str:
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", raw_text) if p.strip()]
    rendered: list[str] = []

    link_pattern = re.compile(r"\[([^\]]+)\]\((https?://[^)\s]+)\)")

    for para in paragraphs:
        parts: list[str] = []
        last_idx = 0

        for match in link_pattern.finditer(para):
            parts.append(html.escape(para[last_idx : match.start()]))
            label = html.escape(match.group(1))
            url = match.group(2).strip()

            if url in allowed_urls:
                safe_url = html.escape(url, quote=True)
                parts.append(
                    f'<a href="{safe_url}" target="_blank" rel="noopener noreferrer">{label}</a>'
                )
            else:
                parts.append(label)

            last_idx = match.end()

        parts.append(html.escape(para[last_idx:]))
        rendered.append(f"<p>{''.join(parts)}</p>")

    return "\n        ".join(rendered)


def build_html(sections: list[tuple[str, str]]) -> str:
    now_utc = datetime.now(timezone.utc)
    date_label = now_utc.strftime("%A, %d %B %Y")
    timestamp_label = now_utc.strftime("%Y-%m-%d %H:%M UTC")

    sections_html = "\n\n".join(
        f"""    <section class="topic">
      <h2>{html.escape(topic)}</h2>
      <div class="summary">
        {body_html}
      </div>
    </section>"""
        for topic, body_html in sections
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Morning Digest — {html.escape(date_label)}</title>
  <style>
    :root {{
      color-scheme: light dark;
      --bg: #ffffff;
      --fg: #111111;
      --muted: #666666;
      --border: #e2e2e2;
      --link: #0b57d0;
    }}
    @media (prefers-color-scheme: dark) {{
      :root {{
        --bg: #0f0f0f;
        --fg: #e8e8e8;
        --muted: #8e8e8e;
        --border: #262626;
        --link: #7cacf8;
      }}
    }}
    * {{
      box-sizing: border-box;
    }}
    body {{
      margin: 0;
      padding: 2.5rem 1.25rem 4rem;
      background: var(--bg);
      color: var(--fg);
      font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", "Courier New", monospace;
      font-size: 14px;
      line-height: 1.7;
    }}
    main {{
      max-width: 72ch;
      margin: 0 auto;
    }}
    header {{
      padding-bottom: 1.25rem;
      margin-bottom: 2rem;
      border-bottom: 1px solid var(--border);
    }}
    h1 {{
      margin: 0 0 0.25rem;
      font-size: 1.15rem;
      font-weight: 700;
      letter-spacing: -0.01em;
    }}
    .meta {{
      color: var(--muted);
      font-size: 0.85rem;
    }}
    .topic {{
      margin-bottom: 2.25rem;
      padding-bottom: 1.75rem;
      border-bottom: 1px solid var(--border);
    }}
    .topic:last-of-type {{
      border-bottom: none;
    }}
    h2 {{
      margin: 0 0 0.85rem;
      font-size: 0.95rem;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      color: var(--muted);
    }}
    .summary p {{
      margin: 0 0 1rem;
    }}
    .summary p:last-child {{
      margin-bottom: 0;
    }}
    a {{
      color: var(--link);
      text-decoration: underline;
      text-underline-offset: 2px;
    }}
    a:hover {{
      opacity: 0.8;
    }}
    footer {{
      margin-top: 2.5rem;
      color: var(--muted);
      font-size: 0.8rem;
    }}
  </style>
</head>
<body>
  <main>
    <header>
      <h1>MORNING DIGEST</h1>
      <div class="meta">{html.escape(date_label)} · Generated {html.escape(timestamp_label)}</div>
    </header>

{sections_html}

    <footer>
      Automated briefing · Grounded in source RSS feeds
    </footer>
  </main>
</body>
</html>
"""


def upload_to_neocities(local_path: Path, remote_path: str) -> None:
    with local_path.open("rb") as f:
        resp = requests.post(
            "https://neocities.org/api/upload",
            headers={"Authorization": f"Bearer {NEOCITIES_API_KEY}"},
            files={remote_path: f},
            timeout=30,
        )
    if not resp.ok:
        raise RuntimeError(
            f"Neocities upload failed ({resp.status_code}): {resp.text}"
        )
    print(f"[info] Uploaded {local_path} -> Neocities:/{remote_path}", flush=True)


def main() -> None:
    feeds = load_feeds()
    sections: list[tuple[str, str]] = []
    topics = list(feeds.items())

    for idx, (topic, urls) in enumerate(topics):
        items = collect_topic_items(topic, urls)
        if not items:
            sections.append((topic, "<p>No recent items collected for this section.</p>"))
        else:
            allowed_urls = {item["link"] for item in items}
            prompt = build_prompt(topic, items)
            try:
                summary_md = call_openrouter_with_fallback(topic, prompt)
                summary_html = sanitize_and_render_paragraphs(summary_md, allowed_urls)
            except Exception as exc:
                print(f"[error] {topic}: summary generation failed: {exc}", flush=True)
                summary_html = "<p>Briefing temporarily unavailable for this section.</p>"

            sections.append((topic, summary_html))

        if idx < len(topics) - 1:
            time.sleep(TOPIC_DELAY_SECONDS)

    html_output = build_html(sections)
    OUTPUT_HTML.write_text(html_output, encoding="utf-8")
    print(f"[info] Wrote {OUTPUT_HTML}", flush=True)

    upload_to_neocities(OUTPUT_HTML, "digest.html")


if __name__ == "__main__":
    main()


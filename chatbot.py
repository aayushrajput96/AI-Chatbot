import os
import sys
import requests
from bs4 import BeautifulSoup
from huggingface_hub import InferenceClient
import re
from typing import List, Tuple, Dict

# Constants
TOP_K_CHUNKS = 3

# Global client instance
client = None


def fetch_html(url: str, timeout: int = 15) -> str:
    headers = {
        "User-Agent": "Mozilla/5.0 (compatible; ChatbotScraper/1.0; +https://example.com/bot)"
    }
    resp = requests.get(url, headers=headers, timeout=timeout)
    resp.raise_for_status()
    return resp.text


def dedup(seq: List[str]) -> List[str]:
    seen = set()
    out = []
    for s in seq:
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out


def extract_content(html: str) -> Dict[str, List[str]]:
    soup = BeautifulSoup(html, "html.parser")

    title = soup.title.string.strip() if soup.title and soup.title.string else ""

    meta_desc = ""
    md = soup.find("meta", attrs={"name": "description"})
    if md and md.get("content"):
        meta_desc = md.get("content").strip()
    else:
        og = soup.find("meta", attrs={"property": "og:description"})
        if og and og.get("content"):
            meta_desc = og.get("content").strip()

    headings = []
    for tag in soup.find_all(re.compile("^h[1-3]$")):
        text = tag.get_text(separator=" ", strip=True)
        if text:
            headings.append(text)

    paragraphs = []
    main = soup.find("main")
    if main:
        p_tags = main.find_all("p")
    else:
        article = soup.find("article")
        p_tags = article.find_all("p") if article else soup.find_all("p")

    for p in p_tags:
        text = p.get_text(separator=" ", strip=True)
        if text and len(text) > 20:
            paragraphs.append(text[:2000].strip())

    # If too few paragraphs, supplement with div text
    if len(paragraphs) < 5:
        divs = soup.find_all("div")
        for d in divs:
            text = d.get_text(separator=" ", strip=True)
            if text and len(text) > 200:
                paragraphs.append(text[:2000].strip())
            if len(paragraphs) >= 20:
                break

    headings = dedup(headings)
    paragraphs = dedup(paragraphs)

    return {
        "title": [title] if title else [],
        "meta": [meta_desc] if meta_desc else [],
        "headings": headings,
        "paragraphs": paragraphs
    }


def ask_hf_cerebras_chat(messages: List[Dict]) -> str:
    """
    Sends the chat messages to huggingface_hub InferenceClient with Cerebras provider,
    returns the assistant's reply.
    """
    try:
        completion = client.chat.completions.create(
            model="openai/gpt-oss-120b",
            messages=messages
        )
        return completion.choices[0].message.get("content", "").strip()
    except Exception as e:
        return f"[Error calling Hugging Face Cerebras API: {str(e)}]"


def normalize_text(s: str) -> List[str]:
    """Lowercase, remove non-alphanum, split into words."""
    s = s.lower()
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    words = [w for w in s.split() if len(w) > 1]
    return words


def score_chunk_against_query(chunk: str, query_words: set) -> int:
    c_words = set(normalize_text(chunk))
    return len(query_words & c_words)


def retrieve_top_chunks(structured: Dict[str, List[str]], query: str, top_k: int = 3) -> List[Tuple[int, str]]:
    chunks = []
    for kind in ("title", "meta", "headings", "paragraphs"):
        for text in structured.get(kind, []):
            # Convert plural to singular label (e.g., headings -> heading)
            label_kind = kind[:-1] if kind.endswith('s') else kind
            chunks.append((label_kind, text))

    query_words = set(normalize_text(query))

    scored = []
    for i, (kind, text) in enumerate(chunks):
        sc = score_chunk_against_query(text, query_words)
        if kind in ("title", "meta", "heading"):
            sc += 1  # Boost score for these chunk types
        scored.append((sc, i, kind, text))

    scored.sort(key=lambda x: (x[0], -x[1]), reverse=True)

    nonzero = [s for s in scored if s[0] > 0]
    picked = nonzero[:top_k] if len(nonzero) >= 1 else scored[:top_k]

    results = []
    for sc, i, kind, text in picked:
        label = f"[{kind} #{i}]"
        results.append((i, f"{label} {text}"))
    return results


def build_messages_for_api(relevant_chunks: List[Tuple[int, str]], user_input: str, site_url: str) -> List[Dict]:
    system_prompt = (
        "You are an assistant that answers user questions using ONLY the provided website context.\n"
        "If the answer is not in the provided context, say you don't know or that the information isn't available on the website.\n"
        "When you can answer from the site context, cite the chunk labels (e.g., [paragraph #5]) used.\n"
        "Be concise and factual. Do NOT hallucinate facts outside the provided context."
    )

    context_text = "\n\n".join([f"{chunk}" for _, chunk in relevant_chunks])

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "system", "content": f"Website URL: {site_url}"},
        {"role": "system", "content": f"Context chunks (top {len(relevant_chunks)}):\n\n{context_text}"},
        {"role": "user", "content": f"User question: {user_input}\n\nAnswer using only the context above. If not present, say you don't know."}
    ]
    return messages


def main():
    print("\n=== Website-aware Console Chatbot (Hugging Face Cerebras) ===\n")

    hf_token = os.getenv("HF_TOKEN")
    if not hf_token:
        hf_token = input("Enter your Hugging Face API key (HF_TOKEN env var): ").strip()
    if not hf_token:
        print("No API key provided. Exiting.")
        sys.exit(1)

    global client
    client = InferenceClient(provider="cerebras", api_key=hf_token)

    url = input("\nEnter website URL to load (example: https://botpenguin.com/): ").strip()
    if not url.startswith("http"):
        url = "https://" + url

    print(f"\nFetching content from: {url} ...")
    try:
        html = fetch_html(url)
    except Exception as e:
        print(f"Failed to fetch URL: {e}")
        sys.exit(1)

    print("Parsing website content...")
    structured = extract_content(html)

    title = structured.get("title", [""])[0] if structured.get("title") else "(no title found)"
    meta = structured.get("meta", [""])[0] if structured.get("meta") else "(no meta description found)"
    n_head = len(structured.get("headings", []))
    n_para = len(structured.get("paragraphs", []))
    print("\n--- Website Summary ---")
    print(f"Title: {title}")
    print(f"Meta: {meta}")
    print(f"Headings: {n_head}, Paragraph blocks: {n_para}")
    print("-----------------------\n")

    combined_chunks = []
    for kind in ("title", "meta", "headings", "paragraphs"):
        for text in structured.get(kind, []):
            label_kind = kind[:-1] if kind.endswith('s') else kind
            combined_chunks.append((label_kind, text))

    if len(combined_chunks) == 0:
        print("No textual content could be extracted from the site. Chatbot cannot proceed.")
        sys.exit(1)

    print("Chatbot is ready. Type your question and press Enter. Type 'exit' to quit.\n")

    while True:
        user_input = input("You: ").strip()
        if user_input.lower() in ("exit", "quit"):
            print("Exiting. Goodbye!")
            break
        if not user_input:
            continue

        relevant = retrieve_top_chunks(structured, user_input, top_k=TOP_K_CHUNKS)
        if not relevant:
            # fallback to first chunks if no match found
            relevant = [(i, f"[fallback] {text}") for i, (_, text) in enumerate(combined_chunks[:TOP_K_CHUNKS])]

        messages = build_messages_for_api(relevant, user_input, url)

        print("\n[Using site context to answer — please wait...]\n")
        answer = ask_hf_cerebras_chat(messages)
        print("Bot:", answer)
        print("\n---\n")


if __name__ == "__main__":
    main()


import hashlib
import re


def chunk_pages(pages, chunk_size=1200, overlap=180):
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("Require chunk_size > overlap >= 0")

    output = []

    for page in pages:
        text = re.sub(r"\s+", " ", page["text"]).strip()
        start = 0

        while start < len(text):
            end = min(start + chunk_size, len(text))

            if end < len(text):
                boundary = text.rfind(" ", start, end)

                if boundary > start + chunk_size // 2:
                    end = boundary

            content = text[start:end].strip()

            if content:
                key = (
                    f'{page["source"]}:'
                    f'{page["page"]}:'
                    f'{start}:'
                    f'{content}'
                )

                metadata = {
                    k: page.get(k)
                    for k in (
                        "source",
                        "doc_id",
                        "title",
                        "document_type",
                        "page",
                    )
                }

                output.append({
                    **metadata,
                    "chunk_id": hashlib.sha1(
                        key.encode()
                    ).hexdigest(),
                    "text": content,
                })

            if end >= len(text):
                break

            start = max(end - overlap, start + 1)

    return output

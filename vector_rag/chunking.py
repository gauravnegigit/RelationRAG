
import json


def create_chunks(text, chunk_size=500, overlap=50):

    words = text.split()

    chunks = []

    start = 0

    while start < len(words):

        end = start + chunk_size

        chunk_words = words[start:end]

        chunk_text = " ".join(chunk_words)

        chunks.append(chunk_text)

        start += chunk_size - overlap

    return chunks


if __name__ == "__main__":

    with open(
        "data/processed/extracted_pages.json",
        "r",
        encoding="utf-8"
    ) as file:

        pages = json.load(file)

    all_chunks = []

    for page in pages:

        chunks = create_chunks(page["text"])

        for index, chunk in enumerate(chunks):

            all_chunks.append({
                "document_name": page["document_name"],
                "page_number": page["page_number"],
                "chunk_id": index,
                "text": chunk
            })

    with open(
        "data/processed/chunks.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            all_chunks,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("CHUNKING COMPLETED!")
    print("Total chunks:", len(all_chunks))

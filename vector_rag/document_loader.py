
import fitz
import os
import json


def extract_pdf(pdf_path):

    if not os.path.exists(pdf_path):
        print("PDF file not found!")
        return []

    document = fitz.open(pdf_path)

    extracted_data = []

    for page_number, page in enumerate(document, start=1):

        text = page.get_text("text").strip()

        if text:
            page_data = {
                "document_name": os.path.basename(pdf_path),
                "page_number": page_number,
                "text": text
            }

            extracted_data.append(page_data)

    document.close()

    return extracted_data


if __name__ == "__main__":

    pdf_folder = os.path.join("data", "documents")

    all_pages = []

    for filename in os.listdir(pdf_folder):

        if filename.lower().endswith(".pdf"):

            pdf_path = os.path.join(pdf_folder, filename)

            print("Reading:", filename)

            pages = extract_pdf(pdf_path)

            all_pages.extend(pages)

    # Create processed folder
    output_folder = os.path.join("data", "processed")
    os.makedirs(output_folder, exist_ok=True)

    # Save extracted text as JSON
    output_path = os.path.join(output_folder, "documents.json")

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(all_pages, file, indent=4, ensure_ascii=False)

    print("\nPDF TEXT SAVED SUCCESSFULLY!")
    print("Total pages extracted:", len(all_pages))
    print("Saved at:", output_path)

import os
from pathlib import Path
from dotenv import load_dotenv
from groq import Groq

# Project root locate karna
project_root = Path(__file__).resolve().parent.parent

# .env file load karna
load_dotenv(project_root / ".env", override=True)

# API key read karna
api_key = os.getenv("GROQ_API_KEY")

# Groq client create karna
client = Groq(api_key=api_key)

print("Groq client connected successfully!")

def generate_answer(question, context):

    prompt = f"""
    Answer the question using only the provided context.

    If the answer is not available in the context,
    clearly say that the information is not available.

    Context:
    {context}

    Question:
    {question}

    Answer:
    """

    response = client.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0.2
    )

    return response.choices[0].message.content

# Testing the LLM
sample_context = """
RAG stands for Retrieval-Augmented Generation.
It combines information retrieval with language generation.
It helps LLMs answer questions using external knowledge.
"""

question = "What is RAG and why is it used?"

answer = generate_answer(question, sample_context)

print("\nQuestion:", question)
print("\nGenerated Answer:")
print(answer)
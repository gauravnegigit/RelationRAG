
import os
from pathlib import Path
from dotenv import load_dotenv
from groq import Groq

# Find the project root folder
project_root = Path(__file__).resolve().parent.parent

# Load .env and overwrite old environment variables
env_path = project_root / ".env"
load_dotenv(dotenv_path=env_path, override=True)

# Read API key
api_key = os.getenv("GROQ_API_KEY")

print("Checking API configuration...")

if not env_path.exists():
    print("ERROR: .env file not found!")
    raise SystemExit

if not api_key:
    print("ERROR: API key not found!")
    raise SystemExit

api_key = api_key.strip()

# Show masked key details only
print("API key loaded: YES")
print("Key starts with:", api_key[:4])
print("Key ends with:", api_key[-4:])
print("Key length:", len(api_key))

# Test authentication
try:
    client = Groq(api_key=api_key)

    print("\nTesting Groq authentication...")

    models = client.models.list()

    print("AUTHENTICATION SUCCESSFUL!")
    print("Groq models available:", len(models.data))

except Exception as error:
    print("\nAUTHENTICATION FAILED!")
    print(error)

from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
import os

load_dotenv()

# --- CHOOSE YOUR MODEL HERE ---
# repo_id = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"      # Tiny/Fast
# repo_id = "mistralai/Mistral-7B-Instruct-v0.3"      # Best All-rounder
repo_id = "microsoft/Phi-3.5-mini-instruct"           # Very smart small model
# repo_id = "google/gemma-2-9b-it"                    # High IQ (Requires Access Request)
# ------------------------------

print(f"Loading model: {repo_id}...")

llm = HuggingFaceEndpoint(
    repo_id=repo_id,
    task="text-generation",
    temperature=0.7,
    max_new_tokens=512,
    huggingfacehub_api_token=os.getenv("HUGGINGFACEHUB_API_TOKEN") 
)

# ChatHuggingFace wraps the LLM to handle user/system/assistant formatting automatically
chat_model = ChatHuggingFace(llm=llm)

try:
    # We use chat_model.invoke (not llm.invoke) to get the proper Message object back
    result = chat_model.invoke("What is the capital of Nepal? Tell me one fun fact about it.")
    
    print("\n--- Response ---")
    print(result.content)

except Exception as e:
    print(f"Error: {e}")
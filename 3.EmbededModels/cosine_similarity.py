import os
import numpy as np
from dotenv import load_dotenv
from langchain_aws import BedrockEmbeddings

# Load credentials
load_dotenv()

def calculate_cosine_similarity():
    print("\n" + "="*50)
    print("APPROACH 1: Cosine Similarity (Vector Math)")
    print("="*50)

    # 1. Setup the Embedding Model
    # We MUST use Titan for embeddings. Nova Lite does not support this.
    try:
        embeddings = BedrockEmbeddings(
            model_id="amazon.titan-embed-text-v2:0",
            region_name="us-east-1",
            aws_access_key_id=os.getenv("aws_access_key_id"),
            aws_secret_access_key=os.getenv("aws_secret_access_key"),
            aws_session_token=os.getenv("aws_session_token"),
        )
    except Exception as e:
        print(f"Credential Error: {e}")
        return

    # 2. Define Documents
    doc_1 = "The stock market crashed today due to inflation fears."
    doc_2 = "Wall Street saw a significant drop as inflation rose." # Semantically similar
    doc_3 = "The chef prepared a delicious pasta dish for dinner."  # Completely different

    print(f"Doc 1: {doc_1}")
    print(f"Doc 2: {doc_2}")
    print(f"Doc 3: {doc_3}\n")

    # 3. Generate Vectors (Lists of floats)
    vector_1 = embeddings.embed_query(doc_1)
    vector_2 = embeddings.embed_query(doc_2)
    vector_3 = embeddings.embed_query(doc_3)

    # 4. Define Cosine Similarity Function
    def cosine_sim(v1, v2):
        dot_product = np.dot(v1, v2)
        norm_v1 = np.linalg.norm(v1)
        norm_v2 = np.linalg.norm(v2)
        return dot_product / (norm_v1 * norm_v2)

    # 5. Calculate Scores
    score_1_2 = cosine_sim(vector_1, vector_2)
    score_1_3 = cosine_sim(vector_1, vector_3)

    print(f"Similarity (Doc 1 vs Doc 2): {score_1_2:.4f} (High Match)")
    print(f"Similarity (Doc 1 vs Doc 3): {score_1_3:.4f} (Low Match)")

if __name__ == "__main__":
    calculate_cosine_similarity()
import os
import numpy as np
from dotenv import load_dotenv
from langchain_aws import BedrockEmbeddings

# 1. Load credentials
load_dotenv()

# 2. Initialize the Bedrock Embeddings Model
# Note: We use 'amazon.titan-embed-text-v2:0' which is optimized for embeddings.
# Nova Lite is for generation; Titan is for embeddings.
embeddings = BedrockEmbeddings(
    model_id="amazon.titan-embed-text-v2:0",
    region_name="us-east-1",
    aws_access_key_id=os.getenv("aws_access_key_id"),
    aws_secret_access_key=os.getenv("aws_secret_access_key"),
    aws_session_token=os.getenv("aws_session_token"),
)


# PART 1: SINGLE QUERY EMBEDDING

def run_single_embedding():
    print("\n" + "="*50)
    print("STEP 1: SINGLE TEXT EMBEDDING")
    print("="*50)

    text = "Amazon Nova Lite is a powerful multimodal model."
    
    try:
        # embed_query is used for single strings (e.g., user questions)
        vector = embeddings.embed_query(text)
        
        print(f"Text: '{text}'")
        print(f"Vector Length: {len(vector)}")
        print(f"First 5 dimensions: {vector[:5]}")
    except Exception as e:
        print(f"Error: {e}")


# PART 2: DOCUMENT BATCH EMBEDDING

def run_batch_embedding():
    print("\n" + "="*50)
    print("STEP 2: BATCH DOCUMENT EMBEDDING")
    print("="*50)

    docs = [
        "The sky is blue and the sun is shining.",
        "Apples and oranges are delicious fruits.",
        "Python is a versatile programming language.",
        "Artificial Intelligence is changing the world."
    ]

    try:
        # embed_documents is used for lists of text (e.g., database records)
        vectors = embeddings.embed_documents(docs)
        
        print(f"Processed {len(vectors)} documents.")
        for i, vec in enumerate(vectors):
            print(f"Doc {i+1} Vector Length: {len(vec)}")
    except Exception as e:
        print(f"Error: {e}")


# PART 3: SEMANTIC SIMILARITY (The "Why")

def run_semantic_similarity():
    print("\n" + "="*50)
    print("STEP 3: CALCULATING SEMANTIC SIMILARITY")
    print("="*50)

    # We will compare a query to two different sentences
    query = "I need to fix my computer code."
    
    sentence_a = "The developer is debugging the Python script." # Semantically similar
    sentence_b = "The chef is cooking a delicious meal."         # Semantically different

    try:
        # 1. Get embeddings
        vec_query = embeddings.embed_query(query)
        vec_a = embeddings.embed_query(sentence_a)
        vec_b = embeddings.embed_query(sentence_b)

        # 2. Calculate Cosine Similarity
        # (Dot product of normalized vectors assumes magnitude is 1, which Titan does approx)
        def cosine_similarity(v1, v2):
            return np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))

        score_a = cosine_similarity(vec_query, vec_a)
        score_b = cosine_similarity(vec_query, vec_b)

        print(f"Query: '{query}'")
        print(f"-"*30)
        print(f"Sentence A: '{sentence_a}'")
        print(f"Similarity Score: {score_a:.4f} (High Match)")
        print(f"-"*30)
        print(f"Sentence B: '{sentence_b}'")
        print(f"Similarity Score: {score_b:.4f} (Low Match)")
        
    except Exception as e:
        print(f"Error: {e}")


# EXECUTION
if __name__ == "__main__":
    run_single_embedding()
    run_batch_embedding()
    run_semantic_similarity()
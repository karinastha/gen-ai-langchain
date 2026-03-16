import os
from dotenv import load_dotenv
from langchain_aws import ChatBedrock
from langchain_core.output_parsers import StrOutputParser

# Load environment variables (.env file)
load_dotenv()

# Initialize Nova Lite
llm = ChatBedrock(
    model_id="amazon.nova-lite-v1:0",
    region_name="us-east-1",
    # Ensure these are set in your .env file or environment
    aws_access_key_id=os.getenv("aws_access_key_id"),
    aws_secret_access_key=os.getenv("aws_secret_access_key"),
    aws_session_token=os.getenv("aws_session_token"),
    model_kwargs={"temperature": 0.5, "max_new_tokens": 1000}
)

# Common parser to get string instead of AIMessage
parser = StrOutputParser()

def print_graph(chain):
    """Helper function to print the ASCII graph safely"""
    print("\n--- Chain Graph ---")
    try:
        chain.get_graph().print_ascii()
    except Exception:
        print("Note: Install 'grandalf' to visualize the graph: `pip install grandalf`")
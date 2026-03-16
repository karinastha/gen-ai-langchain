from langchain_aws import ChatBedrock
from dotenv import load_dotenv

# Load credentials from .env
load_dotenv()

# 1. Initialize the Nova Lite model (Equivalent to 'llm = OpenAI(...)')
llm = ChatBedrock(
    model_id="amazon.nova-lite-v1:0",
    region_name="us-east-1",
    model_kwargs={
        "temperature": 0,
        "max_new_tokens": 500
    }
)

# 2. Invoke the model (Equivalent to line 8 in your image)
result = llm.invoke("What is the capital of India?")

# 3. Print the result
print(result)
print(result.content)
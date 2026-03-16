import os
from dotenv import load_dotenv
from langchain_aws import ChatBedrock
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage


load_dotenv()

model = ChatBedrock(
    model_id="amazon.nova-lite-v1:0",
    region_name="us-east-1",
    aws_access_key_id=os.getenv("aws_access_key_id"),
    aws_secret_access_key=os.getenv("aws_secret_access_key"),
    aws_session_token=os.getenv("aws_session_token"),
    model_kwargs={"temperature": 0.7, "max_new_tokens": 512}
)

#Initialize History (Memory)
# We start with a SystemMessage to set the behavior
chat_history = [
    SystemMessage(content="You are a helpful and concise AI assistant.")
]

print("--- Start Chatting (Type 'exit' to stop) ---")

while True:
    user_input = input("\nYou: ")
    
    if user_input.lower() in ["exit", "quit"]:
        break

    # Add User Message to History
    chat_history.append(HumanMessage(content=user_input))

    try:
        # Send the ENTIRE history to the model
        response = model.invoke(chat_history)
        
        print(f"AI: {response.content}")

        # Add AI Response to History (This is how it remembers!)
        chat_history.append(AIMessage(content=response.content))

    except Exception as e:
        print(f"Error: {e}")

print("Chat finished.")
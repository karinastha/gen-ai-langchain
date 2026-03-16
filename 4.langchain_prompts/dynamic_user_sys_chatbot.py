import os
from dotenv import load_dotenv
from langchain_aws import ChatBedrock
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

# 1. Load credentials
load_dotenv()

# 2. Initialize Model
model = ChatBedrock(
    model_id="amazon.nova-lite-v1:0",
    region_name="us-east-1",
    aws_access_key_id=os.getenv("aws_access_key_id"),
    aws_secret_access_key=os.getenv("aws_secret_access_key"),
    aws_session_token=os.getenv("aws_session_token"),
    model_kwargs={"temperature": 0.7, "max_new_tokens": 512}
)

print("--- Chat Setup ---")

# 3. Dynamic Inputs: Get Topic and Persona from the user first
topic = input("What TOPIC do you want to discuss? (e.g., Python, Football, Cooking): ")
persona = input("What PERSONA should the AI adopt? (e.g., Strict Teacher, Funny Friend, Expert): ")

# 4. Dynamic System Message
# We inject the {topic} and {persona} variables into the instructions
system_instruction = f"You are a {persona}. You are an expert specifically in {topic}. If the user asks about anything else, politely decline."

# Initialize History with the Dynamic System Message
chat_history = [
    SystemMessage(content=system_instruction)
]

print(f"\n--- Starting Chat about '{topic}' (Type 'exit' to stop) ---")

while True:
    raw_user_input = input("\nYou: ")
    
    if raw_user_input.lower() in ["exit", "quit"]:
        break

    # 5. Dynamic User Message
    # Instead of sending just the input, we wrap it to remind the model of the context.
    # This helps keep the model focused on the topic even if the conversation gets long.
    formatted_user_message = f"Context: {topic}. Question: {raw_user_input}"

    # Add the formatted message to history
    chat_history.append(HumanMessage(content=formatted_user_message))

    try:
        # Send history
        response = model.invoke(chat_history)
        
        print(f"AI: {response.content}")

        # Add AI Response to History
        chat_history.append(AIMessage(content=response.content))

    except Exception as e:
        print(f"Error: {e}")

print("Chat finished.")
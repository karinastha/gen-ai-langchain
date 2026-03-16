import json
import os
from dotenv import load_dotenv
from langchain_aws import ChatBedrock
from langchain_core.messages import HumanMessage, SystemMessage

# 1. Load credentials
load_dotenv()

# 2. Initialize the Nova Lite Model
# We pass credentials explicitly to ensure it connects successfully
llm = ChatBedrock(
    model_id="amazon.nova-lite-v1:0",
    region_name="us-east-1",
    aws_access_key_id=os.getenv("aws_access_key_id"),
    aws_secret_access_key=os.getenv("aws_secret_access_key"),
    aws_session_token=os.getenv("aws_session_token"),
    model_kwargs={
        "temperature": 0,      # Keep it deterministic
        "max_new_tokens": 500  # Limit output length
    }
)

def get_analysis(system_instruction, user_input):
    """
    Uses LangChain to send a System + User message to the model.
    """
    messages = [
        SystemMessage(content=system_instruction),
        HumanMessage(content=user_input)
    ]
    
    try:
        response = llm.invoke(messages)
        return response.content
    except Exception as e:
        print(f"Error calling model: {e}")
        return None

# ==========================================
# PART 1: SENTIMENT ANALYSIS
# ==========================================
def run_sentiment_analysis():
    print("\n" + "="*50)
    print("STEP 1: SENTIMENT ANALYSIS (via LangChain)")
    print("="*50)

    texts = [
        "I had an amazing experience at the new restaurant downtown!",
        "The service was terrible, and I will never go back.",
        "It was an okay movie, nothing special.",
        "The product quality is outstanding, I highly recommend it.",
        "I'm extremely disappointed with my purchase.",
        "The weather is nice today."
    ]

    system_prompt = """
    You are an AI Sentiment Analyst. 
    Analyze the user's text and determine if the sentiment is Positive, Negative, or Neutral.
    
    Output Format:
    Return ONLY a raw JSON object with these exact keys:
    {
        "Text": "The original text",
        "Sentiment": "Positive/Negative/Neutral",
        "Reasoning": "Explanation of why you chose this sentiment"
    }
    """

    for text in texts:
        result_text = get_analysis(system_prompt, text)
        
        if result_text:
            try:
                # Parse the JSON string from the model
                data = json.loads(result_text)
                print(json.dumps(data, indent=4))
            except json.JSONDecodeError:
                print(f"Raw output (not JSON): {result_text}")

# ==========================================
# PART 2: CONTENT MODERATION
# ==========================================
def run_content_moderation():
    print("\n" + "="*50)
    print("STEP 2: CONTENT MODERATION (via LangChain)")
    print("="*50)

    texts = [
        "I can't believe they hired such an incompetent person!",
        "This is a wonderful community, and I love being part of it.",
        "The event was a disaster; the organizers did a horrible job.",
        "You are such an idiot for thinking that!",
        "I support everyone who works hard to achieve their dreams.",
        "Get lost, no one wants you here!"
    ]

    system_prompt = """
    You are an AI Content Moderator. 
    Analyze the text to see if it is harmful, offensive, or inappropriate.
    
    Output Format:
    Return ONLY a raw JSON object with these exact keys:
    {
        "Text": "The original text",
        "Identified Issue": "Specific issue (e.g. Offensive Content, Harassment) or 'None'",
        "Moderation Action": "Action to take (e.g. Warning, Removal) or 'No action required'",
        "Reasoning": "Explanation of the decision"
    }
    """

    for text in texts:
        result_text = get_analysis(system_prompt, text)
        
        if result_text:
            try:
                data = json.loads(result_text)
                print(json.dumps(data, indent=4))
            except json.JSONDecodeError:
                print(f"Raw output (not JSON): {result_text}")

# ==========================================
# EXECUTION
# ==========================================
if __name__ == "__main__":
    run_sentiment_analysis()
    run_content_moderation()
import streamlit as st
import os
from dotenv import load_dotenv
from langchain_aws import ChatBedrock
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# 1. Load Environment Variables
load_dotenv()

# 2. Page Setup
st.set_page_config(page_title="Research Tool")

# 3. Initialize the Nova Lite Model
llm = ChatBedrock(
    model_id="amazon.nova-lite-v1:0",
    region_name="us-east-1",
    aws_access_key_id=os.getenv("aws_access_key_id"),
    aws_secret_access_key=os.getenv("aws_secret_access_key"),
    aws_session_token=os.getenv("aws_session_token"),
    model_kwargs={
        "temperature": 0,
        "max_new_tokens": 500
    }
)

# 4. Create the Prompt Template
# This defines the "structure" of the conversation
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are an expert research assistant. Your goal is to provide clear, concise summaries on the requested topics."),
    ("human", "{topic}")
])

# 5. Create the Chain (LCEL)
# Logic: Input -> Apply Template -> Send to LLM -> Parse Output to String
chain = prompt | llm | StrOutputParser()

# --- UI START ---

st.header('Research Tool')

user_input = st.text_input('Enter your prompt', placeholder="e.g. Summarize the attention is all you need paper")

if st.button('Summarize'):
    if not user_input:
        st.warning("Please enter some text first.")
    else:
        with st.spinner("Processing..."):
            try:
                # Invoke the chain with the specific variable defined in the prompt ({topic})
                response = chain.invoke({"topic": user_input})
                
                # Display the result
                st.write(response)
                
            except Exception as e:
                st.error(f"Error: {e}")
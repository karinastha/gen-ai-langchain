from langchain_community.document_loaders import WebBaseLoader
from langchain_core.prompts import ChatPromptTemplate
from helper import llm, parser


target_url = "https://www.flipkart.com/"
print(f"--- 1. Loading content from: {target_url} ---")

#  Load the data
# WebBaseLoader fetches the HTML and strips it down to text
loader = WebBaseLoader(target_url)
docs = loader.load()

# 'docs' is a list of Document objects. 
# We grab the content of the first (and usually only) document.
raw_content = docs[0].page_content

# Pre-processing (Important!)
# Web pages are often huge. We clean whitespace and limit the length 
# so we don't hit the LLM's token limit (Max tokens).
clean_content = " ".join(raw_content.split())

# Let's just take the first 5000 characters for this example
trimmed_content = clean_content[:5000] 
print(f"Loaded {len(clean_content)} characters. Using first 5000 for summary.")

summary_prompt = ChatPromptTemplate.from_template(
    """
    You are a research assistant. 
    Read the following text from a website and write a concise 
    3-point summary of what this page is about.

    WEBSITE TEXT:
    {text}
    """
)

chain = summary_prompt | llm | parser
print("\n--- 2. Generating Summary ---")
result = chain.invoke({"text": trimmed_content})
print(result)
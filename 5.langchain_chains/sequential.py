from langchain_core.prompts import ChatPromptTemplate
from helper import llm, parser, print_graph

# Step 1: Generate Company Name
name_prompt = ChatPromptTemplate.from_template(
    "Generate a creative name for a company that makes {product}."
)
name_chain = name_prompt | llm | parser

# Step 2: Generate Slogan 
# Note: This prompt expects 'company_name' as input
slogan_prompt = ChatPromptTemplate.from_template(
    "Write a catchy slogan for the company: {company_name}"
)
slogan_chain = slogan_prompt | llm | parser

# Combine: Map output of Chain 1 to the input key required by Chain 2
overall_chain = (
    {"company_name": name_chain} 
    | slogan_chain
)


print_graph(overall_chain)
print("\n--- Execution Result ---")
response = overall_chain.invoke({"product": "AI-powered Coffee Machines"})
print(response)
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from helper import llm, parser, print_graph

# 1. Classification Chain
classification_prompt = ChatPromptTemplate.from_template(
    """Given the user input, classify it as either 'MATH' or 'HISTORY'. 
    Do not add any other text.
    Input: {input}"""
)
classifier_chain = classification_prompt | llm | parser

# 2. Define the specialized branches
math_chain = ChatPromptTemplate.from_template("Solve this math problem: {input}") | llm | parser
history_chain = ChatPromptTemplate.from_template("Explain the history of: {input}") | llm | parser
general_chain = ChatPromptTemplate.from_template("Answer this general question: {input}") | llm | parser

# 3. Define routing logic
def route(info):
    # 'info' contains the output from the classifier (topic) and original input
    topic = info["topic"].strip().upper()
    print(f"DEBUG: Classified as {topic}")
    
    if "MATH" in topic:
        return math_chain
    elif "HISTORY" in topic:
        return history_chain
    else:
        return general_chain

# 4. Build the full chain
# We use RunnablePassthrough to keep the original 'input' available for the final chain
full_chain = (
    {"topic": classifier_chain, "input": RunnablePassthrough()} 
    | RunnableLambda(route)
)

# Visualize
print_graph(full_chain)

# Run
print("\n--- Test 1: Math ---")
print(full_chain.invoke("What is 25 * 4?"))

print("\n--- Test 2: History ---")
print(full_chain.invoke("Who was Julius Caesar?"))
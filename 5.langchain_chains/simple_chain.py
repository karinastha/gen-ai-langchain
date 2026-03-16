from langchain_core.prompts import ChatPromptTemplate
from helper import llm, parser, print_graph


prompt = ChatPromptTemplate.from_template("Tell me a one-sentence joke about {topic}.")
chain = prompt | llm | parser

print_graph(chain)
print("\n--- Execution Result ---")
response = chain.invoke({"topic": "cloud computing"})
print(response)
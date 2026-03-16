# run two chain at the same time on the same input 
# you take one input and send it to Step A and Step B simultaneously. They run independently, and the final result combines both their answers.

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableParallel
from helper import llm, parser, print_graph

# Branch 1: Pros
pros_chain = (
    ChatPromptTemplate.from_template("List 3 benefits of {topic}.") 
    | llm 
    | parser
)

# Branch 2: Cons
cons_chain = (
    ChatPromptTemplate.from_template("List 3 downsides of {topic}.") 
    | llm 
    | parser
)

# Combine using RunnableParallel
map_chain = RunnableParallel(
    benefits=pros_chain,
    downsides=cons_chain
)

# Visualize
print_graph(map_chain)

# Run
print("\n--- Execution Result ---")
result = map_chain.invoke({"topic": "Freelancing"})

print(f"--- BENEFITS ---\n{result['benefits']}")
print(f"\n--- DOWNSIDES ---\n{result['downsides']}")
WHAT ARE WE BUILDING?
i am building data engineer helper chat bot tool
feeding data to LLM -> ALL THE DOCS THAT IS ESSENTIAL FOR DE , DOCS PROVIDED BY LFT , DOCS THAT HAS COMPETENCY METRICS AS according to the designation,
Examples of questions:
-give me interview questions for DE,
-give me scenario based question based on python big data , AWS
-why dbt is used? , explain its usecase
-explain pyspark how does it handle distributed sys


level select , asc -> python , sql , aws ,
q1) give me scenario based queetions based on python
ans: how do you handle large data when loading from one source to another ?


WHY ARE WE BUILDING?
i'm building this for me because it will help me during thee interview preparation, 
i can just rely on my chat bot, so that i dont have to go back and forth multiple chatbots
i wont have to read multiple articles : take reference from article , based on that provide the ans
it provides each questions answer like : defination , usecase , example based on real world, 
it might have additional info like: if user asked what is data validation ? then we can talk about pydantic as well 
mermaid charts 


INITIAL SCOPE
- AI should be able to ans (SQL, PYTHON, AWS)
- AI should be able to tailor ans based on the competency matrix,
- Format of ans should be (defination , usecase , charts, example based on real world)
- This is the conversation not a Q&A

HOW Are we gonna build this?
- USER CAN SELECT LEVEL on UI
- give me interview questions for DE
python []
sql []
orchestration tool []
AWS []
provide competency docs file based on the user level to LLM in system prompt
system : include scenario based

- give me scenario based question based on python big data?
1. provide LLM original user query in user propmt
2. provide comprehensive doc file based on user level - (3md file for each level: topics , level (asc topics))
3. if user hasn't specify number of questions , max -10


to do: read about structure output using LLM , How tool calling can be used to get the struct output






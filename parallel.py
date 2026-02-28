import os
import asyncio
from typing import Optional

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import Runnable, RunnableParallel, RunnablePassthrough

from dotenv import load_dotenv
from pathlib import Path
load_dotenv(Path(__file__).resolve().parent / ".env")
env_path = Path(__file__).resolve().parent / ".env"


try:
    llm: Optional[ChatOpenAI] = ChatOpenAI(model="gpt-4o-mini", temperature=0.7)
except Exception as e:
    print(f"Error initializing ChatOpenAI: {e}")
    llm = None

#Define Independent Chains
#These three chain represent distinct tasks that can be executed in parallel

summarize_chain: Runnable = (ChatPromptTemplate.from_messages([
    ("system", "Summarize the following topic concisely:"),
    ("user", "{topic}")
]) | llm | StrOutputParser())

questions_chain: Runnable = (ChatPromptTemplate.from_messages([
    ("system", "Generate three insightful questions about the following topic:"),
    ("user", "{topic}")
]) | llm | StrOutputParser())

terms_chain: Runnable = (ChatPromptTemplate.from_messages([
    ("system", "List five key terms related to the following topic, seperated by commas:"),
    ("user", "{topic}")
]) | llm | StrOutputParser())

#Build the Parallel + Synthesis Chain
#Define the block of tasks to run in parallel. The results of 
# these, along with the original topic will be fed into the next step.
map_chain = RunnableParallel({
    "summary": summarize_chain,
    "questions": questions_chain,
    "key_terms": terms_chain,
    "topic": RunnablePassthrough()  # Pass the original topic through to the next step
})

#Define the final synthesis prompt which will combine the parallel results. 
synthesis_prompt = ChatPromptTemplate.from_messages([
    ("system", """Based on the following information:
     Summary: {summary}
     Related_Questions: {questions}
     Key_Terms: {key_terms}
     Synthesize a comprehensive answer."""),
     ("user", "Original Topic: {topic}")
])

#Construct the full chain by piping the parallel results directly
# into the synthesis prompt, followed by the LLM and output parser. 
full_parallel_chain = map_chain | synthesis_prompt | llm | StrOutputParser()

#Run the chain
async def run_parallel_example(topic: str) -> None:
    """Asynchrounously invokes the parallel processing chain with 
    a specified topeic and prints the final synthesized output.
    Args:
        topic: The input topic to be processed by the LangChain chains."""
    if not llm:
        print("LLM is not initialized. Please check your API key and model configuration.")
        return
    print(f"\n--- Running Parallel LangChain for topic: '{topic}' ---")
    try:
        response= await full_parallel_chain.ainvoke(topic)
        print("\n--- Final Synthesized Response ---")
        print(response)
    except Exception as e:
        print(f"Error during chain execution: {e}")
if __name__ == "__main__":
    test_topic = "The History of the Ratchet"
    asyncio.run(run_parallel_example(test_topic))

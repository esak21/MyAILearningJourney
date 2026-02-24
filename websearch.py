from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_groq import ChatGroq
from tavily import TavilyClient
from langchain_tavily import TavilySearch
from src.utils.models import AgentResponseModel
load_dotenv()

tavily = TavilyClient()



@tool
def search(query: str) -> dict:
    """
    Tool That searches the Internet
    Args:
        query: str
    Returns
        Search results
    """
    print(f"Searching for: {query}")
    return tavily.search(query = query)

def main():
    print("Lets create an agent to start the web search...")

    # Create the LLM
    llm = ChatGroq(
        #model="qwen/qwen3-32b",
        model="openai/gpt-oss-120b",
        #model="llama-3.3-70b-versatile",
        temperature=0,
        model_kwargs={"tool_choice": "auto"}
    )

    apptools = [search, TavilySearch()]
    agent = create_agent(llm, tools = apptools )



    result = agent.invoke(
        {"messages":  HumanMessage(content="2025 oscars winner for best picture")}
    )


    print("----------------* * * *----------------")
    print(result)










if __name__ == "__main__":
    main()

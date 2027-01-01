# Chapter 2: the same agent, searching the web with the Tavily SDK
from dotenv import load_dotenv

load_dotenv()
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_anthropic import ChatAnthropic
from tavily import TavilyClient

# The client picks up your Tavily API key from the environment
tavily= TavilyClient()

# Our own tool wrapping Tavily (the search here is real, not simulated)
def search(query: str) -> str:
    """
    A simple search tool that simulates searching for information.
    ARGS:
        query (str): The search query.
    RETURNS:
        str: A simulated search result.
    """
    print(f"Searching for: {query}")
    # Simulate a search result
    return tavily.search(query)

llm = ChatAnthropic(model="claude-opus-5-6")
tools=[search]
agent = create_agent(llm, tools=tools)

def main():
    print("Hello from the LangChain search agent!")
    # Simulate a user query
    user_query = "Search me 3 job postings for an AI engineer using LangChain in Bangalore or Delhi NCR from LinkedIn and list their details."
    response = agent.invoke({"messages": [HumanMessage(content=user_query)]})
    print(response)



if __name__ == "__main__":
    main()

from dotenv import load_dotenv

load_dotenv()
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_anthropic import ChatAnthropic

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
    return "Tokyo weather is sunny with a high of 25°C and a low of 18°C."


llm = ChatAnthropic(model="claude-opus-5-6")
tools=[search]
agent = create_agent(llm, tools=tools)

def main():
    print("Hello from the LangChain search agent!")
    # Simulate a user query
    user_query = "What is the weather like in Tokyo today?"
    response = agent.invoke({"messages": [HumanMessage(content=user_query)]})
    print(response)



if __name__ == "__main__":
    main()

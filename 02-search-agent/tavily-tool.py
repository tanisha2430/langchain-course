from dotenv import load_dotenv

load_dotenv()
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_anthropic import ChatAnthropic
from langchain_tavily import TavilySearch


llm = ChatAnthropic(model="claude-opus-5-6")
tools=[TavilySearch()]
agent = create_agent(llm, tools=tools)

def main():
    print("Hello from the LangChain search agent!")
    # Simulate a user query
    user_query = "Search me 3 job postings for an AI engineer using LangChain in Bangalore or Delhi NCR from LinkedIn and list their details."
    response = agent.invoke({"messages": [HumanMessage(content=user_query)]})
    print(response)



if __name__ == "__main__":
    main()

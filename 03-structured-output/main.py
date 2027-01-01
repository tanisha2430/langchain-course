# Chapter 3: get the agent's answer as a Python object instead of free text
from dotenv import load_dotenv

load_dotenv()
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_anthropic import ChatAnthropic
from langchain_tavily import TavilySearch
from typing import List
from pydantic import BaseModel, Field

# Pydantic classes describe the shape of the answer we want
class Source(BaseModel):
    """Schema for a source of information."""
    url:str = Field(description="The URL of the source.")

class AgentResponse(BaseModel):
    """Schema for the agent's response."""
    answer:str = Field(description="The answer to the user's query.")
    sources:List[Source] = Field(default_factory=list, description="A list of sources used to generate the answer.")


llm = ChatAnthropic(model="claude-opus-5-6")
tools=[TavilySearch()]
# response_format makes the agent return data matching AgentResponse
agent = create_agent(llm, tools=tools, response_format=AgentResponse)

def main():
    print("Hello from the LangChain search agent!")
    # Simulate a user query
    user_query = "Search me 3 job postings for an AI engineer using LangChain in Bangalore or Delhi NCR from LinkedIn and list their details."
    response = agent.invoke({"messages": [HumanMessage(content=user_query)]})
    # The object itself is in response["structured_response"]
    print(response)



if __name__ == "__main__":
    main()

# Chapter 2: Agents and tools

## Files
- `main.py`: fake search tool
- `tavily-search.py`: your own tool using the Tavily SDK
- `tavily-tool.py`: LangChain's ready-made `TavilySearch`

## Key ideas
- **Agent**: a model that calls tools in a loop until the task is done.
- **Tool**: a function the model can ask to run. The model does not run it; the agent does.
- `create_agent(model, tools=[...], system_prompt=...)` builds the agent.

## How one run works
1. Your `HumanMessage` goes to the model.
2. The model replies with a tool call (`AIMessage.tool_calls`).
3. The agent runs the tool and adds a `ToolMessage` with the result.
4. The model reads it, then calls another tool or answers.

## The agent loop (ReAct)
```
Query
  |
  v
Thought  - - - - >  Answer
  |      ^
Action   Observation
  v      |
    Tool
```
- **Thought**: the model decides what to do next.
- **Action**: it asks for a tool, with arguments.
- **Observation**: the tool's result goes back to the model.
- This repeats until the model has enough to give the **Answer**.

## Layer 1: agent loop + function calling
`create_agent` runs this loop for you. Writing it yourself shows what happens inside, at two levels.

| Level | What you use |
|---|---|
| LangChain | `@tool`, `bind_tools()`, `init_chat_model()`, `ToolMessage` |
| Raw (no framework) | hand-written JSON schemas, `ollama.chat()` |

The model must support tool calling (for example `qwen3`; `gemma3` does not).

### With LangChain
```python
from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langchain_core.messages import HumanMessage, ToolMessage

@tool
def get_weather(city: str) -> str:
    """Get the weather for a city."""
    return f"{city}: sunny, 25C"

llm = init_chat_model("ollama:qwen3").bind_tools([get_weather])
messages = [HumanMessage("Weather in Tokyo?")]

for _ in range(5):                      # limit, so it cannot loop forever
    reply = llm.invoke(messages)        # Thought
    messages.append(reply)
    if not reply.tool_calls:            # Answer
        print(reply.text)
        break
    for call in reply.tool_calls:       # Action
        result = get_weather.invoke(call["args"])
        messages.append(ToolMessage(result, tool_call_id=call["id"]))  # Observation
```

### Raw
```python
import ollama

def get_weather(city: str) -> str:
    return f"{city}: sunny, 25C"

# You write the description of the tool yourself
schema = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
}
messages = [{"role": "user", "content": "Weather in Tokyo?"}]

for _ in range(5):
    reply = ollama.chat(model="qwen3", messages=messages, tools=[schema]).message
    messages.append(reply)
    if not reply.tool_calls:
        print(reply.content)
        break
    for call in reply.tool_calls:
        result = get_weather(**call.function.arguments)
        messages.append({"role": "tool", "tool_name": call.function.name, "content": result})
```

**Difference:** LangChain builds the JSON schema from your function and works the same across providers. Raw code is specific to one provider.

## Layer 2: agent loop + raw ReAct prompt
No function calling at all. The model only writes text, and your code reads it.

- **ReAct prompt**: tells the model which tools exist and the exact format to reply in.
- **Regex**: pulls the tool name and input out of the model's text.
- **Scratchpad**: the history of Thought / Action / Observation, sent back on every turn.
- **Stop sequence**: stops the model at `Observation:`, so it cannot invent the tool's result.

```python
import re
import ollama

def get_weather(city: str) -> str:
    return f"{city}: sunny, 25C"

tools = {"get_weather": get_weather}

PROMPT = """Answer the question. You have one tool:
get_weather: takes a city name, returns the weather.

Use this format:
Thought: what to do next
Action: the tool name
Action Input: the tool input
Observation: the tool result
(repeat if needed)
Final Answer: the answer

Question: {question}
{scratchpad}"""

question = "What is the weather in Tokyo?"
scratchpad = ""

for _ in range(5):
    prompt = PROMPT.format(question=question, scratchpad=scratchpad)
    text = ollama.chat(
        model="qwen3",
        messages=[{"role": "user", "content": prompt}],
        options={"stop": ["Observation:"], "temperature": 0},
    ).message.content

    if "Final Answer:" in text:
        print(text.split("Final Answer:")[-1].strip())
        break

    match = re.search(r"Action:\s*(\w+)\s*Action Input:\s*(.+)", text)
    if not match:
        result = "Wrong format. Use Action and Action Input."
    elif match[1] not in tools:
        result = f"Unknown tool: {match[1]}"
    else:
        result = tools[match[1]](match[2].strip())
    scratchpad += f"{text.strip()}\nObservation: {result}\n"
```

**Layer 1 vs Layer 2:** with function calling the model returns a structured tool call. With a ReAct prompt it returns plain text that you parse, which breaks easily if the model ignores the format.

## Writing tools
- The **docstring** is the tool description, so say clearly what the tool does.
- **Type hints** define the tool's inputs.
- `@tool` (from `langchain.tools`) turns a function into a tool. A plain function also works.

## Running the agent
- Input: `agent.invoke({"messages": [...]})`
- Final answer: `response["messages"][-1].text`

## Tavily
- A search service built for LLMs. Needs a Tavily API key.
- `TavilySearch(max_results=5, topic="general")`; `topic` can also be `"news"` or `"finance"`.

## More on tools
- `model.bind_tools([...])` gives a model tools without an agent. You then run the tool calls yourself.
- Change a tool's name or description with `@tool("name", description="...")`.
- `config` and `runtime` are reserved argument names. Use `runtime: ToolRuntime` to read agent state.
- `@tool(return_direct=True)` returns the tool's output as the final answer.

## Narrowing a Tavily search
- `include_domains=["linkedin.com"]`: search only these sites.
- `time_range="week"`: recent results only (`day`, `week`, `month`, `year`).
- `search_depth="advanced"`: more thorough search.

## Watching the agent work
- `agent.stream(...)` shows steps as they happen.
- LangSmith shows each tool call and its result.

## Good to know
- Memory between runs needs a `checkpointer`.
- Set a `recursion_limit` to stop a runaway loop and its cost.

Docs: https://docs.langchain.com/oss/python/langchain/agents and https://docs.langchain.com/oss/python/langchain/tools

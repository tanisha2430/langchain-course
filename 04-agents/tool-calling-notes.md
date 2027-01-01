# Tool calling (function calling)

## What it is
"Tool calling" and "function calling" mean the same thing. The model does not run anything: it **asks** for a function to be run, with arguments. Your code runs it and sends back the result.

## The flow
1. You send the question **and** a list of tools.
2. The model replies with a tool call: a name and arguments.
3. Your code runs the function.
4. You send the result back.
5. The model asks for another tool, or gives the final answer.

## Tool calling in LangChain

### 1. Define a tool
```python
from langchain.tools import tool

@tool
def get_product_price(product: str) -> float:
    """Look up the price of a product in the catalog."""
    return {"laptop": 1299.99}.get(product, 0)
```
`@tool` takes the **name** from the function, the **description** from the docstring and the **arguments** from the type hints.

```python
get_product_price.name                         # "get_product_price"
get_product_price.args                         # the argument schema
get_product_price.invoke({"product": "laptop"})  # run it yourself
```

### 2. Create a model and bind the tools
```python
from langchain.chat_models import init_chat_model

llm = init_chat_model("ollama:qwen3:1.7b", temperature=0)
llm_with_tools = llm.bind_tools([get_product_price])
```
`bind_tools` only **tells** the model about the tools. It runs nothing.

### 3. Read the tool calls
```python
response = llm_with_tools.invoke(messages)   # an AIMessage
response.tool_calls
# [{"name": "get_product_price", "args": {"product": "laptop"}, "id": "...", ...}]
```
An empty list means the model gave its final answer in `response.text`.

### 4. Run the tool and send the result back
```python
from langchain_core.messages import ToolMessage

messages.append(response)                    # the model's request goes in first
for call in response.tool_calls:
    result = tools_dict[call["name"]].invoke(call["args"])
    messages.append(ToolMessage(content=str(result), tool_call_id=call["id"]))
```
`tool_call_id` links each result to the request it answers. Then invoke the model again.

### The shortcut: `create_agent`
```python
from langchain.agents import create_agent

agent = create_agent(llm, tools=[get_product_price])
result = agent.invoke({"messages": [{"role": "user", "content": "Price of a laptop?"}]})
print(result["messages"][-1].text)
```
It does steps 2 to 4 in a loop for you.

## What the model sees about a tool
| Part | Purpose |
|---|---|
| name | which tool to call |
| description | when to use it |
| parameters | JSON Schema: argument names, types, which are required |

```json
{
  "type": "function",
  "function": {
    "name": "get_product_price",
    "description": "Look up the price of a product in the catalog.",
    "parameters": {
      "type": "object",
      "properties": {"product": {"type": "string"}},
      "required": ["product"]
    }
  }
}
```
The outer shape differs between providers; the idea is the same.

## LangChain and raw Ollama
| Step | LangChain | Raw Ollama |
|---|---|---|
| Define a tool | `@tool` builds the schema | you write the JSON schema |
| Give tools to the model | `llm.bind_tools(tools)` | `ollama.chat(..., tools=...)` |
| Read the calls | `response.tool_calls` | `response.message.tool_calls` |
| Name and arguments | `call["name"]`, `call["args"]` | `call.function.name`, `call.function.arguments` |
| Send the result | `ToolMessage(content, tool_call_id)` | `{"role": "tool", "tool_name", "content"}` |

## Function calling vs ReAct prompt
| | Function calling | ReAct prompt |
|---|---|---|
| Tools described in | structured schemas | text in the prompt |
| Model replies with | structured tool call | plain text |
| You read it with | `tool_calls` | regex |
| Reliability | higher | breaks if the format drifts |
| Needs | a model that supports tools | any text model |

## Function calling advantages

| Advantage | What you get |
|---|---|
| **Structured and reliable** | JSON output, follows a schema, easy to parse (no regex) |
| **Efficient and cheaper** | lower latency, fewer tokens, direct calls |
| **Convenient for developers** | simple setup, models are trained for it, no hand-written format prompt |

### Structured flow
```
User request
     |
     v
JSON function call output
     |
     v
Execute tool
     |
     v
Return result
```

Note: a schema guides the model but does not always guarantee correct arguments. Some providers offer a "strict" mode that enforces it. Still check the values before using them.

## Function calling: opaque reasoning
The drawback: the model can return a tool call without showing why.

```
User: "What's the weather in Boston?"
        |
        v
  [ Internal reasoning, hidden ]
  Why this function? How were the args chosen? What other options?
        |
        v
{"name": "get_weather", "args": {"city": "Boston"}}
```

**Problems**
- No intermediate thoughts visible
- The decision process cannot be seen
- Wrong calls are hard to debug
- No explanation for the argument choices
- Model behaviour is hard to audit
- Trust: "why did it do that?"

### Compared with ReAct (transparent)
```
Thought: I need weather info for Boston...
Action: get_weather["Boston"]
Observation: Sunny, 72°F
Thought: Perfect, I have the answer...
```

### Keep in mind
- A written "Thought" is also text from the model. It may not be the real reason for its choice.
- Some models can return their reasoning, or a summary of it, along with tool calls.
- With either method, tracing (LangSmith) shows every call, argument and result.

## Writing good tools
- Use a clear name and a description that says when to use the tool.
- Add type hints to every argument.
- List the allowed values, such as `bronze, silver, gold`.
- Keep each tool to one job.

## Safety
- The arguments come from the model, so check them before use.
- Handle unknown tool names and errors, and send the error back to the model.
- Limit the number of loop steps.
- Ask a human before tools that delete, send or pay.

## In this folder
- `1_agent_loop_langchain_tool_calling.py`: LangChain tool calling
- `2_agent_loop_raw_function_calling.py`: Ollama with hand-written schemas
- `3_ReAct_prompt_calling.py`: no function calling, just a prompt and regex

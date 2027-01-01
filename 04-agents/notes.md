# Chapter 4: Agents

## The AI agent loop
A plain model answers once. An **agent** can act, look at the result, and decide what to do next, until the task is done.

**Agent = model + tools + loop**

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

| Step | What happens |
|---|---|
| Query | the user asks something |
| Thought | the model decides: answer now, or use a tool? |
| Action | the model names a tool and its arguments |
| Tool | **your code** runs it (the model never runs anything itself) |
| Observation | the result is added to the conversation |
| Answer | the model has enough, so it stops asking for tools |

This Thought, Action, Observation pattern is called **ReAct** (Reason + Act).

### Example
Query: "Is it warmer in Tokyo or Delhi?"
1. Thought: I need both temperatures. Action: `get_weather("Tokyo")`
2. Observation: 25C. Action: `get_weather("Delhi")`
3. Observation: 18C
4. Answer: Tokyo is warmer.

### How the messages grow
```
MESSAGES
 system     "You are a helpful shopping assistant..."
 user       "What is the price of a laptop with gold discount?"

------------------------- iter 1: LLM responds -------------------------
 assistant  tool_call: get_product_price(product="laptop")   <- LLM DECISION
              | our code executes: get_product_price("laptop")
              v
 tool       "1299.99"                                        <- OBSERVATION

------------------------- iter 2: LLM responds -------------------------
 assistant  tool_call: apply_discount(1299.99, "gold")       <- LLM DECISION
              | our code executes: apply_discount(1299.99, "gold")
              v
 tool       "1000.99"                                        <- OBSERVATION

------------------------- iter 3: LLM responds -------------------------
 assistant  "The laptop with gold discount costs $1,000.99"  <- NO TOOL CALLS = FINAL ANSWER
```

| Role | Who writes it | LangChain class |
|---|---|---|
| system | you (instructions) | `SystemMessage` |
| user | the person asking | `HumanMessage` |
| assistant | the model (tool call or answer) | `AIMessage` |
| tool | your code (the tool's result) | `ToolMessage` |

- The model only **decides**. Your code **executes**.
- The list only grows, and the whole list is sent on every iteration.
- The second call needs the result of the first, so they happen in separate iterations.
- A reply with no tool calls ends the loop.

### In short
```python
while True:
    reply = model(messages)          # Thought
    messages.append(reply)
    if not reply.tool_calls:         # Answer
        break
    for call in reply.tool_calls:    # Action
        messages.append(run(call))   # Observation
```

### Things to remember
- The model has no memory between calls, so the whole history is sent every time. Long loops cost more.
- Always limit the number of steps, or it can loop forever.
- If a tool fails, send the error back as the observation so the model can try again.
- Clear tool names and descriptions help the model pick the right one.
- Be careful with tools that change things (send, delete, pay). Ask a human to approve first.

## The layers
```
+-------------------------------------------------------------+
| Layer 0                                                     |
|   llm = ChatOpenAI(model="gpt-5")                           |
|   tools = [TavilySearch()]                                  |
|   agent = create_agent(model=llm, tools=tools)              |
+-------------------------------------------------------------+
                              |
                              v
+-------------------------------------------------------------+
| Layer 1                                                     |
|   +-----------------------------------------------------+   |
|   | Agent Loop + Function Calling (LangChain)           |   |
|   | @tool, bind_tools(), init_chat_model(), ToolMessage |   |
|   +-----------------------------------------------------+   |
|                             |                               |
|                             v                               |
|   +-----------------------------------------------------+   |
|   | Agent Loop + Function Calling (RAW)                 |   |
|   | Hand-written JSON schemas, ollama.chat()            |   |
|   +-----------------------------------------------------+   |
+-------------------------------------------------------------+
                              |
                              v
+-------------------------------------------------------------+
| Layer 2                                                     |
|   +-----------------------------------------------------+   |
|   | Agent Loop + Raw ReAct Prompt                       |   |
|   | ReAct Prompt, regex, scratchpad                     |   |
|   +-----------------------------------------------------+   |
+-------------------------------------------------------------+
```

## What it means
Each layer down removes some help, so you see more of what happens inside.

| Layer | Who runs the loop | How a tool is requested |
|---|---|---|
| 0 | `create_agent` | function calling, handled for you |
| 1 (LangChain) | your code | `reply.tool_calls` |
| 1 (raw) | your code | `tool_calls`, with schemas you write |
| 2 | your code | plain text that you parse |

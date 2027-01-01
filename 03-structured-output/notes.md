# Chapter 3: Structured output

## Why
Free text is hard to use in code. Structured output gives you data with fixed fields.

## With an agent
```python
agent = create_agent(llm, tools=tools, response_format=AgentResponse)
result = agent.invoke({"messages": [...]})
data = result["structured_response"]   # an AgentResponse object
print(data.answer, data.sources)
```

## Strategies
| Strategy | How it works | Works with |
|---|---|---|
| `ProviderStrategy(Schema)` | uses the provider's own structured output feature | models that support it (e.g. OpenAI, Anthropic, Gemini, xAI) |
| `ToolStrategy(Schema)` | offers the schema to the model as a tool | any model that can call tools |

- Passing the class directly (`response_format=AgentResponse`) lets LangChain choose: `ProviderStrategy` if the model supports it, otherwise `ToolStrategy`.
- Import them from `langchain.agents.structured_output`.
- Claude Opus 5.6 rejects forced tool use, which `ToolStrategy` can rely on, so prefer `ProviderStrategy` with it.

## Schema types
| Type | You get back |
|---|---|
| Pydantic `BaseModel` | a validated object |
| `dataclass`, `TypedDict`, JSON Schema | a dict |

- A JSON Schema dict must be wrapped in a strategy and needs `title` and `description`.
- `Union[A, B]` (pick one of several shapes) works with `ToolStrategy`.
- `Field(description=...)` tells the model what each field means.

## Errors
- `ToolStrategy` retries when the output is invalid (`handle_errors=True` by default).
- `handle_errors=False` raises the error instead.
- It can also be a custom retry message, an exception type, or a function that returns the message.
- Errors you may see: `StructuredOutputValidationError` (data does not match the schema) and `MultipleStructuredOutputsError` (more than one answer object).
- If the model refuses to answer, there may be no `structured_response`, or a validation error.
- A valid object only means the shape is right. Check that facts and URLs are real.

## Without an agent
```python
structured = llm.with_structured_output(AgentResponse)
data = structured.invoke("your question")   # no tools, no search
```
`include_raw=True` also returns the raw message and any parsing error.

Docs: https://docs.langchain.com/oss/python/langchain/structured-output

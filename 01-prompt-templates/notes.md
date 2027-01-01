# Chapter 1: Prompt templates and chains

## Key ideas
- **Chat model**: a wrapper around an LLM (`ChatAnthropic`, `ChatOpenAI`, `ChatOllama`). They share the same methods, so you can swap them.
- **PromptTemplate**: prompt text with `{placeholders}`.
- **Chain**: `prompt | model`. The output of the left side is the input of the right side.
- **Runnable**: anything with `invoke`, `stream` and `batch`. Prompts, models and chains are all runnables.

## Methods
| Method | Use |
|---|---|
| `invoke(input)` | one input, full answer |
| `stream(input)` | answer in chunks as it is written |
| `batch([inputs])` | many inputs in parallel |

## Good to know
- `invoke` on a chat model returns an `AIMessage`, not a string. Use `.text` for the text.
- `temperature` controls randomness (0 = most predictable). Some newer Claude models reject it.
- `init_chat_model("anthropic:<model>")` creates a model from a string.
- API keys are loaded by `load_dotenv()`. Never commit them.
- Very small local models (`gemma3:270m`) can skip parts of your instructions.

## Messages
- `SystemMessage`: instructions for how the model should behave.
- `HumanMessage`: what the user says.
- `AIMessage`: what the model replies.

## Common model settings
`max_tokens` (length limit), `timeout`, `max_retries` (retries rate limits and server errors).

## Setup
- Each provider has its own package: `langchain-anthropic`, `langchain-openai`, `langchain-ollama`.
- Ollama runs on your machine: the app must be running, and the model downloaded with `ollama pull <model>`.

## LangSmith tracing (optional)
Shows every step of a run: prompt, reply, tokens and time.
Settings: `LANGSMITH_TRACING=true`, `LANGSMITH_API_KEY`, `LANGSMITH_PROJECT`.
Outside the default US region, also set `LANGSMITH_ENDPOINT` (yours is `https://aws.api.smith.langchain.com`).

Docs: https://docs.langchain.com/oss/python/langchain/models

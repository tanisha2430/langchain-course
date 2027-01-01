# Chapter 4: Layer 2, agent loop with a raw ReAct prompt (no function calling)
import inspect
import re

from dotenv import load_dotenv

load_dotenv()
import ollama
# traceable sends each run to LangSmith so you can see it step by step
from langsmith import traceable

# Safety limit: stop the loop if the model never gives a final answer
MAX_ITERATIONS = 10
# The local Ollama model (run `ollama pull qwen3:1.7b` first)
MODEL = "qwen3:1.7b"


# --- Tools (plain Python functions, no decorator) ---

@traceable(run_type="tool", name="get_product_price")
def get_product_price(product: str) -> float:
    """Look up the price of a product in the catalog."""
    print(f"    >> Executing get_product_price(product='{product}')")
    prices = {"laptop": 1299.99, "headphones": 149.95, "keyboard": 89.50}
    return prices.get(product, 0)

@traceable(run_type="tool", name="apply_discount")
def apply_discount(price: float, discount_tier: str) -> float:
    """Apply a discount tier to a price and return the final price.
    Available tiers: bronze, silver, gold."""
    print(f"    >> Executing apply_discount(price={price}, discount_tier='{discount_tier}')")
    discount_percentages = {"bronze": 5, "silver": 12, "gold": 23}
    discount = discount_percentages.get(discount_tier, 0)
    return round(price * (1 - discount / 100), 2)


# Map each tool name to the real Python function
tools = {
    "get_product_price": get_product_price,
    "apply_discount": apply_discount,
}

# CHANGE 3: Delete the JSON schemas. Tools now live inside the prompt as plain text.
# We derive descriptions from the functions themselves using inspect.


def get_tool_descriptions(tools_dict):
    descriptions = []
    for tool_name, tool_function in tools_dict.items():
        # __wrapped__ bypasses decorator wrappers (e.g., @traceable adds *, config=None)
        original_function = getattr(tool_function, "__wrapped__", tool_function)
        signature = inspect.signature(original_function)
        docstring = inspect.getdoc(tool_function) or ""
        descriptions.append(f"{tool_name}{signature} - {docstring}")
    return "\n".join(descriptions)


# NOTE: Ollama can also auto-generate these schemas if you pass the functions
# directly as tools (similar to LangChain's @tool decorator):
#   tools_for_llm = [get_product_price, apply_discount]
# However, this requires your docstrings to follow the Google docstring format
# so Ollama can parse parameter descriptions from the Args section.


# --- ReAct Prompt ---
# Based on the "hwchase17/react" prompt from LangChain Hub, plus our own rules.
# The tools and the reply format are described in plain text instead of JSON schemas.

REACT_PROMPT = """Answer the following questions as best you can. You have access to the following tools:

{tools}

Rules:
- Never guess a price. Get it with get_product_price.
- Never calculate a discount yourself. Use apply_discount.
- Action Input holds only the values. For apply_discount write: price, tier

Use the following format:

Question: the input question you must answer
Thought: you should always think about what to do
Action: the action to take, should be one of [{tool_names}]
Action Input: the input to the action
Observation: the result of the action
... (this Thought/Action/Action Input/Observation can repeat N times)
Thought: I now know the final answer
Final Answer: the final answer to the original input question

Begin!

Question: {question}
Thought:{scratchpad}"""


# run_type="llm" marks this step as a model call in LangSmith
@traceable(name="Ollama Chat", run_type="llm")
def ollama_chat_traced(prompt):
    return ollama.chat(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        think=False,
        # Stop before "Observation:", so the model cannot invent a tool result
        options={"temperature": 0, "stop": ["Observation:"]},
    )


def run_tool(tool_name: str, tool_input: str):
    if tool_name not in tools:
        return f"Unknown tool: {tool_name}"

    # The input is plain text, e.g. "1299.99, gold", so we split it into arguments
    args = [part.split("=")[-1].strip().strip("\"'") for part in tool_input.split(",") if part.strip()]
    try:
        if tool_name == "apply_discount":
            args[0] = float(args[0].lstrip("$"))
        return tools[tool_name](*args)
    except (TypeError, ValueError) as error:
        # Send the problem back so the model can try again
        return f"Bad input: {error}"


# --- Agent Loop ---

# Wraps the whole agent run so it shows up in LangSmith
@traceable(name="agent_loop_react_prompt")
def run_agent(question: str):
    print(f"Question: {question}")
    print("=" * 60)

    # The scratchpad is the history of Thought / Action / Observation
    scratchpad = ""

    for i in range(1, MAX_ITERATIONS + 1):
        print(f"--- iter {i}: LLM responds ---")
        # The whole prompt, including the scratchpad, is sent on every pass
        prompt = REACT_PROMPT.format(
            tools=get_tool_descriptions(tools),
            tool_names=", ".join(tools),
            question=question,
            scratchpad=scratchpad,
        )
        text = ollama_chat_traced(prompt).message.content.strip()
        print(text)

        # Regex pulls the tool name and input out of the model's text
        match = re.search(r"Action:\s*(\w+)[^\n]*\n\s*Action Input:\s*(.+)", text)

        if match:
            observation = run_tool(match.group(1), match.group(2).strip())
        elif "Final Answer:" in text:
            answer = text.split("Final Answer:")[-1].strip()
            print(f"\nFinal answer: {answer}")
            return answer
        else:
            observation = "Wrong format. Use Action and Action Input, or Final Answer."

        print(f"Observation: {observation}")
        scratchpad += f" {text}\nObservation: {observation}\nThought:"

    print("Stopped: reached MAX_ITERATIONS without a final answer.")
    return None


if __name__ == "__main__":
    print("Hello ReAct Prompt Agent (regex + scratchpad)!")
    print()
    result = run_agent("What is the price of a laptop after applying a gold discount?")

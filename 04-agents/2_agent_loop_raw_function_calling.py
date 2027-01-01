# Chapter 4: raw function calling with the Ollama client (no LangChain agent)
from dotenv import load_dotenv

load_dotenv()
import ollama
# traceable sends each run to LangSmith so you can see it step by step
from langsmith import traceable

# Safety limit: stop the loop if the model keeps asking for tools
MAX_ITERATIONS = 30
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
    """Apply a discount tier to a price and return the final price."""
    print(f"    >> Executing apply_discount(price={price}, discount_tier='{discount_tier}')")
    discount_percentages = {"bronze": 5, "silver": 12, "gold": 23}
    discount = discount_percentages.get(discount_tier, 0)
    return round(price * (1 - discount / 100), 2)


# --- Tool schemas (hand-written JSON, sent to Ollama) ---
# The model reads these to learn each tool's name, purpose and arguments.

tools_for_llm = [
    {
        "type": "function",
        "function": {
            "name": "get_product_price",
            "description": "Look up the price of a product in the catalog.",
            "parameters": {
                "type": "object",
                "properties": {
                    "product": {"type": "string", "description": "Product name, e.g. laptop"},
                },
                "required": ["product"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "apply_discount",
            "description": "Apply a discount tier to a price and return the final price. Available tiers: bronze, silver, gold.",
            "parameters": {
                "type": "object",
                "properties": {
                    "price": {"type": "number", "description": "The price before the discount"},
                    "discount_tier": {"type": "string", "description": "bronze, silver or gold"},
                },
                "required": ["price", "discount_tier"],
            },
        },
    },
]

# Map each tool name to the real Python function
TOOLS = {
    "get_product_price": get_product_price,
    "apply_discount": apply_discount,
}


# run_type="llm" marks this step as a model call in LangSmith
@traceable(name="Ollama Chat", run_type="llm")
def ollama_chat_traced(messages):
    return ollama.chat(
        model=MODEL,
        tools=tools_for_llm,
        messages=messages,
        options={"temperature": 0},
    )


# --- Agent Loop ---

# Wraps the whole agent run so it shows up in LangSmith
@traceable(name="agent_loop_raw_function_calling")
def run_agent(question: str):
    print(f"Question: {question}")
    print("=" * 60)

    # The conversation so far: instructions, then the question
    messages = [
        {
            "role": "system",
            "content": (
                "You are a helpful shopping assistant. "
                "You have access to a product catalog tool "
                "and a discount tool.\n\n"
                "STRICT RULES - you must follow these exactly:\n"
                "1. NEVER guess or assume any product price. "
                "You MUST call get_product_price first to get the real price.\n"
                "2. Only call apply_discount AFTER you have received "
                "a price from get_product_price. Pass the exact price "
                "returned by get_product_price - do NOT pass a made-up number.\n"
                "3. NEVER calculate discounts yourself using math. "
                "Always use the apply_discount tool.\n"
                "4. If the user does not specify a discount tier, "
                "ask them which tier to use - do NOT assume one."
            ),
        },
        {"role": "user", "content": question},
    ]

    # Each pass is one Thought -> Action -> Observation step
    for i in range(1, MAX_ITERATIONS + 1):
        print(f"--- iter {i}: LLM responds ---")
        # Ask the model what to do next, and tell it which tools exist
        response = ollama_chat_traced(messages)
        # Keep the model's reply in the history for the next pass
        reply = response.message
        messages.append(reply)

        # No tool requested means this is the final answer
        if not reply.tool_calls:
            print(f"Final answer: {reply.content}")
            return reply.content

        # The model may ask for several tools in one reply
        for call in reply.tool_calls:
            # The tool's name and the arguments the model chose
            tool_name = call.function.name
            tool_args = call.function.arguments
            print(f"    LLM asks for: {tool_name}({tool_args})")

            # Our code runs the tool; the model never runs it itself
            if tool_name in TOOLS:
                result = TOOLS[tool_name](**tool_args)
            else:
                result = f"Unknown tool: {tool_name}"

            # Send the result back; tool_name tells the model which request it answers
            messages.append({"role": "tool", "content": str(result), "tool_name": tool_name})

    print("Stopped: reached MAX_ITERATIONS without a final answer.")
    return None


if __name__ == "__main__":
    print("Hello Raw Function Calling Agent (ollama.chat)!")
    print()
    result = run_agent("What is the price of a laptop after applying a gold discount?")

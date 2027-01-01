# Chapter 4: agents, layer by layer (see notes.md)
from dotenv import load_dotenv

load_dotenv()
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain.tools import tool
# traceable sends each run to LangSmith so you can see it step by step
from langsmith import traceable

# Safety limit: stop the loop if the model keeps asking for tools
MAX_ITERATIONS = 30
# The local Ollama model (run `ollama pull qwen3:1.7b` first)
MODEL = "qwen3:1.7b"


# --- Tools (LangChain @tool decorator) ---


@tool
def get_product_price(product: str) -> float:
    """Look up the price of a product in the catalog."""
    print(f"    >> Executing get_product_price(product='{product}')")
    prices = {"laptop": 1299.99, "headphones": 149.95, "keyboard": 89.50}
    return prices.get(product, 0)


@tool
def apply_discount(price: float, discount_tier: str) -> float:
    """Apply a discount tier to a price and return the final price.
    Available tiers: bronze, silver, gold."""
    print(f"    >> Executing apply_discount(price={price}, discount_tier='{discount_tier}')")
    discount_percentages = {"bronze": 5, "silver": 12, "gold": 23}
    discount = discount_percentages.get(discount_tier, 0)
    return round(price * (1 - discount / 100), 2)


# --- Agent Loop ---

# Wraps the whole agent run so it shows up in LangSmith
@traceable(name="agent_loop")
def run_agent(question: str):
    # The tools the model is allowed to use
    tools = [get_product_price, apply_discount]
    # Look up a tool by name, e.g. tools_dict["apply_discount"]
    tools_dict = {t.name: t for t in tools}

    # The chat model, with temperature=0 so answers are repeatable
    llm = init_chat_model(f"ollama:{MODEL}", temperature=0)
    # Tell the model which tools exist, so it can request them
    llm_with_tools = llm.bind_tools(tools)

    print(f"Question: {question}")
    print("=" * 60)

    # The conversation so far: instructions, then the question
    messages = [
        SystemMessage(
            content=(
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
            )
        ),
        HumanMessage(content=question),
    ]

    # Each pass is one Thought -> Action -> Observation step
    for i in range(1, MAX_ITERATIONS + 1):
        print(f"--- iter {i}: LLM responds ---")
        # Ask the model what to do next
        response = llm_with_tools.invoke(messages)
        # Keep the model's reply in the history for the next pass
        messages.append(response)

        # No tool calls means the model has its final answer
        # No tool requested means this is the final answer
        if not response.tool_calls:
            print(f"Final answer: {response.text}")
            return response.text

        # The model may ask for several tools in one reply
        for call in response.tool_calls:
            print(f"    LLM asks for: {call['name']}({call['args']})")
            # The tool's name and the arguments the model chose
            tool_name = call["name"]
            tool_args = call["args"]
            tool_to_run = tools_dict[tool_name]
            # Our code runs the tool; the model never runs it itself
            result = tool_to_run.invoke(tool_args)
            # Wrap the result so the model can read it next pass
            tool_result = ToolMessage(
                content=str(result),
                tool_call_id=call["id"],
            )
            # Its tool_call_id links it to the request it answers
            messages.append(tool_result)

    print("Stopped: reached MAX_ITERATIONS without a final answer.")
    return None


if __name__ == "__main__":
    print("Hello LangChain Agent (.bind_tools)!")
    print()
    result = run_agent("What is the price of a laptop after applying a gold discount?")

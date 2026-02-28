from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langchain_core.messages import HumanMessage, ToolMessage, SystemMessage
from langsmith import traceable
MAX_ITERATIONS = 10
MODEL = "qwen3:1.7b"
load_dotenv()


@tool
def get_product_price(product_name: str) -> float:
    """ look up for the price of a product in the catalog """
    print(f" >> Looking up price for {product_name}")
    prices = {
        "laptop" : 1259.99,
        "headphone" : 499.99,
        "keyboard": 10.99,
        "mouse": 5.99
    }
    return prices.get(product_name.lower(), 0)


@tool
def get_discount_price(price:float, discount_tier:str) -> float:
    """ Apply discount to a price and return the final price Available Tiers are gold, silver, bronze"""
    print(f" >> Executing the Discounts for {price} with the {discount_tier} Tier package")
    discount_percentage = {
        "gold" : 23,
        "silver" : 11,
        "bronze" : 5
    }
    discount = discount_percentage.get(discount_tier.lower(), 0)
    return round( price * (1 - discount / 100) , 2)



@traceable(name="Ecommerce Agent Loop")
def run_agent(question: str ):
    print(f">> My main Run Agent Method {question}")
    tools = [get_discount_price, get_product_price]
    tool_dict = { t.name: t  for t in tools}

    ##  create the LLM
    llm = init_chat_model(model=f"ollama:{MODEL}", temperature=0)

    llm_with_tools = llm.bind_tools(tools)

    print("> > " * 50)

    app_messages = [
        SystemMessage(
            content= "You are an Ecommerce Agent that can answer questions about the products in the catalog and apply discounts to the prices. "
                     "you have access to the product catalog tool. "
                     "you have access to the discount tool \n\n"
                    "STRICT RULES - ypu must follow these exactly : \n "
                    + "1. NEVER GUESS OR GUESS ANY PRODUCT PRICES \n "
                    + "2. ALWAYS USE THE TOOLS TO GET THE ANSWERS \n "
                    + "3. Never Calculate discount yourself using math always use the get_discount_price tool \n "
                    + "4. You MUST call the get_product_price first to get the price of the product \n "
                    + "5. You MUST call the get_discount_price AFTER you have received a price from the get_product_price. pass the exact value received from the get_product_price dont pass a made-up number \n "
                    + "6. If the user does not specify the discount tier ask them which tier to use - DONT ASSUME ONE"
        ),

        HumanMessage(content=question),
    ]

    for iteration in range(1, MAX_ITERATIONS + 1 ):
        print(f" >>>>> Executing the Iteration {iteration} >>>>>")
        ai_message = llm_with_tools.invoke(app_messages)
        tool_calls = ai_message.tool_calls

        ## If no tool calls which means LLM has answers
        if not tool_calls:
            print(" >>>>> No tool calls found, returning the answer <<<<<")
            print(f"Final Answer is {ai_message.content} ")
            return ai_message.content

        # Execute the Tool Call - Force One Tool per Iteration
        ## LLM can Execute Multiple Tool calls but for Simplicity we do only one at a time
        tool_call = tool_calls[0]
        tool_name = tool_call.get('name')
        tool_args = tool_call.get('args')
        tool_call_id = tool_call.get('id')

        print(f"Tool Selected :: {tool_name} With Args :; {tool_args} Tool Id :: {tool_call_id}")

        # access the Tool Function
        tool_to_use = tool_dict.get(tool_name)

        if tool_to_use is None:
            raise ValueError(f"Tool Not Found for tool name {tool_name}")
        observation = tool_to_use.invoke(tool_args)

        print(f"[Tool Result]  {observation}")
        app_messages.append(ai_message)
        app_messages.append(ToolMessage(content=str(observation), tool_call_id=tool_call_id))

    print("ERROR: Max iterations reached without a final answer")
    return None


if __name__ == "__main__":
    print("Hello Agent ")
    print()
    result = run_agent("What is the price of a laptop after the silver discount?")
    print(result)

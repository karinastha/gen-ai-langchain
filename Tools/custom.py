from langchain_core.tools import tool


@tool
def get_item_price(item_name: str) -> str:
    """
    Useful for finding the price of specific items in the store.
    Input should be the name of the item (e.g., 'milk', 'bread').
    """
    # In a real app, this would query a database
    prices = {
        "milk": "5.00",
        "bread": "2.50",
        "eggs": "3.00",
        "gpu": "999.00"
    }
    key = item_name.lower().strip()
    
    if key in prices:
        return f"The price of {item_name} is ${prices[key]}."
    else:
        return f"Sorry, we don't sell {item_name}."

@tool
def word_length_counter(word: str) -> int:
    """
    Calculates the length of a word. 
    Use this when the user asks how many letters are in a word.
    """
    return len(word)
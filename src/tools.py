
import ast
import json
import operator
from pathlib import Path

from langchain_core.tools import tool


BASE_DIR = Path(__file__).resolve().parent.parent
ORDERS_FILE = BASE_DIR / "data" / "orders.json"


# Supported mathematical operations
OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos
}


def evaluate_expression(node):

    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)):
            return node.value

        raise ValueError("Invalid numeric value.")

    elif isinstance(node, ast.BinOp):

        operation = OPERATORS.get(type(node.op))

        if operation is None:
            raise ValueError("Unsupported mathematical operation.")

        left = evaluate_expression(node.left)
        right = evaluate_expression(node.right)

        if isinstance(node.op, ast.Div) and right == 0:
            raise ZeroDivisionError("Division by zero.")

        return operation(left, right)

    elif isinstance(node, ast.UnaryOp):

        operation = OPERATORS.get(type(node.op))

        if operation is None:
            raise ValueError("Unsupported mathematical operation.")

        return operation(evaluate_expression(node.operand))

    raise ValueError("Invalid mathematical expression.")


# --------------------------------------------------
# 1. Calculator Tool
# --------------------------------------------------

@tool
def calculator(expression: str) -> str:
    """
    Calculate basic mathematical expressions.

    Use this tool when customers ask about
    product totals, discounts or price calculations.
    """

    if not expression or not expression.strip():
        return "Error: Empty mathematical expression."

    if len(expression) > 100:
        return "Error: Mathematical expression is too long."

    try:

        parsed_expression = ast.parse(
            expression,
            mode="eval"
        )

        result = evaluate_expression(
            parsed_expression.body
        )

        if isinstance(result, float) and not result.is_integer():
            return str(round(result, 2))

        return str(result)

    except (SyntaxError, ValueError, TypeError, ZeroDivisionError):
        return "Error: Unable to calculate the expression."


# --------------------------------------------------
# 2. Order Status Tool
# --------------------------------------------------

@tool
def get_order_status(order_id: str) -> str:
    """
    Retrieve order status using the customer's order ID.

    Use this tool when a customer asks about
    delivery or order status.
    """

    if not order_id or not order_id.strip():
        return "Error: Please provide an order ID."

    try:

        with open(ORDERS_FILE, "r", encoding="utf-8") as file:
            orders = json.load(file)

        for order in orders:

            if order["order_id"].lower() == order_id.strip().lower():

                return json.dumps(
                    order,
                    indent=2
                )

        return f"No order found with ID: {order_id}"

    except (FileNotFoundError, json.JSONDecodeError, KeyError):
        return "Error: Unable to retrieve order information."


# --------------------------------------------------
# 3. Register Support Tools
# --------------------------------------------------

support_tools = [
    calculator,
    get_order_status
]


# --------------------------------------------------
# 4. Local Testing
# --------------------------------------------------

if __name__ == "__main__":

    # Calculator test
    result = calculator.invoke({
        "expression": "55000 * 2"
    })

    print("Calculator Result:", result)

    # Order status test
    order_result = get_order_status.invoke({
        "order_id": "ORD1001"
    })

    print("\nOrder Status Result:")
    print(order_result)

    # Registered tools
    print("\nAvailable Support Tools:")

    for support_tool in support_tools:
        print("-", support_tool.name)

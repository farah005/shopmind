import json
from mcp.server.fastmcp import FastMCP

with open("products.json") as f:
    PRODUCTS = {p["id"]: p for p in json.load(f)}

mcp = FastMCP("shopmind-catalog", port=8765)

@mcp.tool()
def get_product_details(product_id: int) -> dict:
    """Return the name, category, color, gender, price (euros) and stock of a product, given its id."""
    p = PRODUCTS.get(product_id)
    return p if p else {"error": f"Unknown product id {product_id}"}

@mcp.tool()
def check_stock(product_id: int) -> str:
    """Tell whether a product is in stock and how many units are left, given its id."""
    p = PRODUCTS.get(product_id)
    if not p:
        return f"Unknown product id {product_id}"
    if p["stock"] == 0:
        return f"Product {product_id} ({p['name']}) is out of stock."
    return f"Product {product_id} ({p['name']}) is in stock: {p['stock']} units left."

if __name__ == "__main__":
    mcp.run(transport="streamable-http")   ## serveur HTTP sur le port 8765

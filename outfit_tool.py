"""GraphRAG retrieval: walk the product graph and turn the sub-graph into facts for the LLM."""
from graph_rules import GOES_WITH, SLOT_OF, colors_match

def outfit_context(products, outfits, product_id):
    """Return (selected ids, text context). outfits is the content of outfits.json."""
    if not 0 <= product_id < len(products):
        return [], f"Unknown product id {product_id}."
    p = products[product_id]
    options = outfits.get(str(product_id))
    if not options:
        return [], f"No outfit suggestion for category {p['category']}."
    ids, lines = [], [f"Starting item: #{p['id']} {p['name']} ({p['category']}, {p['color']}, {p['gender']})."]
    chosen = set()
    for slot in GOES_WITH[SLOT_OF[p["category"]]]:
        if slot == "dress" and chosen & {"top", "bottom"}:
            continue                    # never propose a dress on top of a shirt or trousers
        for pid, _ in options.get(slot, []):
            q = products[pid]
            if q["stock"] > 0:          # best-ranked item of this slot that is in stock
                why = f"{slot} goes with {SLOT_OF[p['category']]}"
                if colors_match(p["color"], q["color"]):
                    why += f"; {q['color']} matches {p['color']}"
                lines.append(f"- {slot}: #{q['id']} {q['name']}, {q['price']} euros. Graph link: {why}.")
                ids.append(pid)
                chosen.add(slot)
                break
    total = sum(products[i]["price"] for i in [product_id] + ids)
    lines.append(f"Total price of the look: {total:.2f} euros.")
    return ids, "\n".join(lines)

"""Fashion rules shared by training (graphrag_gcn.py) and the app (outfit_tool.py)."""
# ---------- 1. Fashion knowledge (hand-written rules) ----------
SLOTS = {
    "top": ["Tshirts", "Shirts", "Tops", "Kurtas", "Tunics"],
    "bottom": ["Jeans", "Trousers", "Shorts", "Skirts", "Track Pants", "Leggings", "Capris"],
    "dress": ["Dresses"],
    "outerwear": ["Jackets", "Sweaters", "Sweatshirts", "Blazers"],
    "shoes": ["Casual Shoes", "Sports Shoes", "Formal Shoes", "Heels", "Flats", "Sandals"],
    "bag": ["Handbags", "Clutches", "Backpacks"],
    "accessory": ["Watches", "Sunglasses", "Belts", "Earrings"],
}
SLOT_OF = {cat: slot for slot, cats in SLOTS.items() for cat in cats}
GOES_WITH = {
    "top": ["bottom", "shoes", "outerwear", "accessory"],
    "bottom": ["top", "shoes", "outerwear", "accessory"],
    "dress": ["shoes", "bag", "accessory"],
    "outerwear": ["top", "bottom", "shoes"],
    "shoes": ["top", "bottom", "dress", "bag"],
    "bag": ["dress", "shoes"],
    "accessory": ["top", "bottom", "dress"],
}
NEUTRALS = {"Black", "White", "Grey", "Beige", "Navy Blue", "Silver", "Off White", "Cream"}
COLOR_PAIRS = [("Blue", "Brown"), ("Red", "Blue"), ("Green", "Brown"), ("Pink", "Blue"),
               ("Yellow", "Blue"), ("Brown", "Tan"), ("Red", "Gold"), ("Purple", "Gold")]
COLOR_OK = {frozenset(p) for p in COLOR_PAIRS}

def colors_match(a, b):
    return a == b or a in NEUTRALS or b in NEUTRALS or frozenset((a, b)) in COLOR_OK

def genders_match(a, b):
    return a == b or (a == "Unisex" and b in ("Men", "Women")) or (b == "Unisex" and a in ("Men", "Women"))

def slots_match(p, q):
    a, b = SLOT_OF.get(p["category"]), SLOT_OF.get(q["category"])
    return b in GOES_WITH.get(a, []) or a in GOES_WITH.get(b, [])

def compatible(p, q):
    return slots_match(p, q) and genders_match(p["gender"], q["gender"]) and colors_match(p["color"], q["color"])

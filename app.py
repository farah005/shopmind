import os, re, sys, hmac, json, time, socket, base64, asyncio, threading, subprocess
from collections import Counter
import numpy as np, faiss, torch, streamlit as st
from PIL import Image
from outfit_tool import outfit_context
from transformers import CLIPModel, CLIPProcessor
from sentence_transformers import SentenceTransformer
from langchain_core.tools import tool
from langchain_groq import ChatGroq
from langgraph.prebuilt import create_react_agent
from langchain_mcp_adapters.client import MultiServerMCPClient

st.set_page_config(page_title="ShopMind · Mode en ligne", page_icon="🛍️", layout="wide",
                   initial_sidebar_state="collapsed")

# =====================================================================================
#  STYLE
# =====================================================================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700;800&display=swap');
:root {
  --plum: #3B0764; --violet: #6D28D9; --rose: #BE185D; --ink: #1A1033; --muted: #4B4463;
  --bg: #F5F2FA; --card: #FFFFFF; --line: #E4DDF0; --green: #047857; --red: #B91C1C;
}
html, body, [class*="css"], .stMarkdown, button, input, textarea { font-family: 'Poppins', sans-serif !important; }
.stApp { background: var(--bg); color: var(--ink); }
#MainMenu, footer, header[data-testid="stHeader"], [data-testid="stSidebar"],
[data-testid="collapsedControl"], [data-testid="stToolbar"] { display: none !important; }
.block-container { padding-top: 1.2rem; max-width: 1250px; }

/* barre du haut */
.topbar { display:flex; justify-content:space-between; align-items:center; background: var(--plum);
          color:#fff; border-radius:16px; padding:14px 26px; margin-bottom:14px; }
.logo { font-size:1.6rem; font-weight:800; letter-spacing:.5px; color:#fff; }
.logo span { color:#F9A8D4; }
.topinfo { font-size:.85rem; color:#EDE9FE; font-weight:500; }

/* navigation (radio en pastilles) */
div[role="radiogroup"] { gap: 10px; margin-bottom: 6px; }
div[role="radiogroup"] label { background:#fff; border:2px solid var(--line); border-radius:999px;
          padding:8px 22px !important; font-weight:600; color:var(--ink) !important; cursor:pointer; }
div[role="radiogroup"] label:has(input:checked) { background: var(--violet); border-color: var(--violet); }
div[role="radiogroup"] label:has(input:checked) p { color:#fff !important; }
div[role="radiogroup"] label > div:first-child { display:none; }
div[role="radiogroup"] p { font-size:1rem !important; font-weight:600; }

/* bannière */
.hero { background: linear-gradient(115deg, var(--plum) 0%, var(--violet) 55%, var(--rose) 100%);
        border-radius:22px; padding:34px 38px; color:#fff; margin:6px 0 20px;
        box-shadow: 0 14px 34px rgba(59,7,100,.28); }
.hero .tag { display:inline-block; background:#FDE68A; color:#5B2100; font-weight:700; font-size:.78rem;
             border-radius:999px; padding:4px 12px; margin-bottom:10px; }
.hero h1 { color:#fff; font-size:2.4rem; font-weight:800; margin:0; line-height:1.15; }
.hero p { color:#FCE7F3; font-size:1.05rem; margin:8px 0 0; font-weight:500; }

/* titres et textes */
h2, h3, .section-title { color: var(--ink) !important; font-weight:700 !important; }
.section-title { font-size:1.25rem; margin: 6px 0 2px; }
.count { color: var(--muted); font-size:.9rem; font-weight:500; margin-bottom:6px; }
label, .stSlider label p, .stSelectbox label p, .stTextInput label p { color: var(--ink) !important; font-weight:600 !important; }

/* champs */
.stTextInput input, .stSelectbox div[data-baseweb="select"] > div {
  border-radius:12px !important; border:2px solid var(--line) !important; background:#fff !important; color:var(--ink) !important; }
.stTextInput input:focus { border-color: var(--violet) !important; }

/* boutons */
.stButton > button { border-radius:999px; border:2px solid var(--violet); color: var(--violet);
                     background:#fff; font-weight:600; padding:6px 18px; transition: all .15s; }
.stButton > button:hover { background: var(--violet); color:#fff; border-color: var(--violet); }
.stButton > button[kind="primary"], button[data-testid="stBaseButton-primary"] {
  background: var(--violet) !important; color:#fff !important; border-color: var(--violet) !important; }
.stFormSubmitButton > button, button[data-testid="stBaseButton-secondaryFormSubmit"] {
  background: var(--rose) !important; color:#fff !important; border:none !important; border-radius:999px !important;
  font-weight:700 !important; height:46px; }
[data-testid="stForm"] { background:#fff; border:2px solid var(--violet) !important; border-radius:18px; padding:14px 16px; }
.cta { background:#fff; border:2px solid var(--line); border-radius:18px; padding:16px 22px; margin:8px 0 14px;
       display:flex; align-items:center; gap:14px; color: var(--ink); font-weight:500; }

/* cartes produits */
.grid { display:grid; grid-template-columns: repeat(auto-fill, minmax(200px, 1fr)); gap:18px; margin:10px 0 6px; }
.card { background: var(--card); border-radius:18px; overflow:hidden; border:1px solid var(--line);
        box-shadow: 0 4px 14px rgba(26,16,51,.07); transition: transform .18s, box-shadow .18s; }
.card:hover { transform: translateY(-5px); box-shadow: 0 14px 28px rgba(26,16,51,.16); }
.card .img { background:#EFEAF7; height:230px; display:flex; align-items:center; justify-content:center; }
.card img { max-height:215px; max-width:90%; object-fit:contain; }
.card .body { padding:12px 14px 14px; }
.card .cat { font-size:.7rem; font-weight:700; letter-spacing:.6px; text-transform:uppercase; color: var(--rose); }
.card .name { font-size:.9rem; font-weight:600; color: var(--ink); line-height:1.3; height:2.6em; overflow:hidden; margin-top:2px; }
.card .meta { font-size:.78rem; color: var(--muted); margin-top:4px; }
.card .row { display:flex; justify-content:space-between; align-items:center; margin-top:10px; }
.card .price { font-weight:800; color: var(--violet); font-size:1.15rem; }
.badge { font-size:.72rem; border-radius:999px; padding:3px 10px; font-weight:700; }
.in { background:#D1FAE5; color: var(--green); } .low { background:#FEF3C7; color:#92400E; } .out { background:#FEE2E2; color: var(--red); }

/* chat */
[data-testid="stChatMessage"] { background:#fff; border:1px solid var(--line); border-radius:18px; padding:14px 16px; }
[data-testid="stChatMessage"] p { color: var(--ink); font-size:.98rem; }
.welcome { background:#fff; border:2px solid var(--line); border-radius:20px; padding:22px 26px; margin-bottom:12px; }
.welcome h3 { margin:0 0 6px; color: var(--plum) !important; }
.welcome p { color: var(--muted); margin:0; }
[data-testid="stChatInput"] textarea { color: var(--ink) !important; }

.footer { text-align:center; color: var(--muted); font-size:.82rem; margin-top:34px; padding:16px;
          border-top:1px solid var(--line); }
</style>
""", unsafe_allow_html=True)

# =====================================================================================
#  ACCÈS PAR MOT DE PASSE (actif seulement si le secret APP_PASSWORD existe, ex. sur Hugging Face)
# =====================================================================================
APP_PASSWORD = os.environ.get("APP_PASSWORD", "")
if APP_PASSWORD and not st.session_state.get("authed"):
    st.markdown("""<div class="topbar"><div class="logo">Shop<span>Mind</span></div>
<div class="topinfo">Accès privé · Démo sur invitation</div></div>""", unsafe_allow_html=True)
    _, mid, _ = st.columns([1, 1.3, 1])
    with mid:
        st.markdown("""<div class="welcome" style="text-align:center">
<h3 style="margin:0 0 6px">Bienvenue chez ShopMind 🔒</h3>
<p style="margin:0">Cette démo est privée. Entrez le mot de passe qui vous a été communiqué.</p></div>""",
                    unsafe_allow_html=True)
        with st.form("login"):
            pwd = st.text_input("Mot de passe", type="password", placeholder="Mot de passe")
            ok = st.form_submit_button("Entrer dans la boutique", use_container_width=True)
        if ok:
            if hmac.compare_digest(pwd.encode(), APP_PASSWORD.encode()):
                st.session_state.authed = True
                st.rerun()
            else:
                st.error("Mot de passe incorrect.")
    st.stop()

# =====================================================================================
#  MOTEUR (modèles, données, agent) – invisible pour le client
# =====================================================================================
@st.cache_resource
def get_loop():
    loop = asyncio.new_event_loop()
    threading.Thread(target=loop.run_forever, daemon=True).start()
    return loop

def run_async(coro):
    return asyncio.run_coroutine_threadsafe(coro, get_loop()).result()

@st.cache_resource(show_spinner="Ouverture de la boutique…")
def load_resources():
    products = json.load(open("products.json"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device).eval()
    clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    image_index = faiss.read_index("image_index.faiss")
    image_vectors = image_index.reconstruct_n(0, image_index.ntotal)
    policy = json.load(open("policy.json"))
    chunks = [f"[{t}] {x}" for t, x in policy.items()]
    text_encoder = SentenceTransformer("all-MiniLM-L6-v2")
    vecs = text_encoder.encode(chunks, normalize_embeddings=True).astype("float32")
    policy_index = faiss.IndexFlatIP(vecs.shape[1]); policy_index.add(vecs)
    thumbs = {}
    for p in products:
        with open(f"images/{p['id']}.jpg", "rb") as f:
            thumbs[p["id"]] = base64.b64encode(f.read()).decode()
    return dict(products=products, device=device, clip_model=clip_model, clip_processor=clip_processor,
                image_index=image_index, image_vectors=image_vectors, chunks=chunks,
                text_encoder=text_encoder, policy_index=policy_index, thumbs=thumbs)

R = load_resources()
PRODUCTS = R["products"]

def _as_tensor(out):
    return out if torch.is_tensor(out) else out.pooler_output

def _norm(v):
    return v / np.linalg.norm(v, axis=1, keepdims=True)

@torch.no_grad()
def embed_text(q):
    inp = R["clip_processor"](text=[q], return_tensors="pt", padding=True, truncation=True).to(R["device"])
    return _norm(_as_tensor(R["clip_model"].get_text_features(**inp)).cpu().numpy().astype("float32"))

@torch.no_grad()
def embed_image(img):
    inp = R["clip_processor"](images=[img.convert("RGB")], return_tensors="pt").to(R["device"])
    return _norm(_as_tensor(R["clip_model"].get_image_features(**inp)).cpu().numpy().astype("float32"))

def ensure_mcp_server():
    """Lance le serveur MCP s'il ne tourne pas déjà (utile hors Colab, ex. Hugging Face)."""
    def is_up():
        with socket.socket() as s:
            return s.connect_ex(("localhost", 8765)) == 0
    if is_up():
        return
    subprocess.Popen([sys.executable, "mcp_server.py"],
                     stdout=open("mcp_server.log", "w"), stderr=subprocess.STDOUT)
    for _ in range(30):
        time.sleep(1)
        if is_up():
            return

@st.cache_resource(show_spinner="Votre assistante arrive…")
def build_agent():
    state = {"results": []}

    def fmt(vec, k, category=""):
        scores, ids = R["image_index"].search(vec, 80 if category else k)
        key = category.lower().strip().rstrip("s")
        pairs = [(pid, s) for pid, s in zip(ids[0].tolist(), scores[0].tolist())
                 if not key or key in (PRODUCTS[pid]["category"] or "").lower()][:k]
        out = []
        for pid, s in pairs:
            if pid not in state["results"]:
                state["results"].append(pid)
            p = PRODUCTS[pid]
            out.append({"id": pid, "name": p["name"], "color": p["color"], "category": p["category"],
                        "price": p["price"], "similarity": round(s, 3)})
        return json.dumps(out)

    @tool
    def search_products_by_text(query: str, category: str = "", k: int = 4) -> str:
        """Search the catalog for products matching a text description, e.g. 'red summer dress'.
        The query must be in English. category is the product type in English singular
        (e.g. 'dress', 'shoe', 'handbag', 'shirt', 'watch'): ALWAYS fill it when the customer names a
        product type, so that only this type is returned. Returns ids, names, colors, categories, prices."""
        return fmt(embed_text(query), k, category)

    @tool
    def search_similar_products(image_path: str, k: int = 4) -> str:
        """Find catalog products that look similar to a photo uploaded by the customer.
        image_path is the path of the uploaded photo."""
        return fmt(embed_image(Image.open(image_path)), k)

    @tool
    def search_store_policy(question: str) -> str:
        """Search the store rules (shipping, returns, refunds, sizes, payment, sales, contact)
        and return the relevant passages. Use it for any question about the store's policies."""
        q = R["text_encoder"].encode([question], normalize_embeddings=True).astype("float32")
        _, ids = R["policy_index"].search(q, 2)
        return "\n".join(R["chunks"][i] for i in ids[0])

    outfits = json.load(open("outfits.json"))

    @tool
    def complete_the_look(product_id: int) -> str:
        """Suggest items that go with a product (complete the look), given its id."""
        ids, context = outfit_context(PRODUCTS, outfits, product_id)
        state["results"].extend(i for i in ids if i not in state["results"])
        return context

    ensure_mcp_server()
    mcp_client = MultiServerMCPClient({"catalog": {"url": "http://localhost:8765/mcp", "transport": "streamable_http"}})
    mcp_tools = run_async(mcp_client.get_tools())

    prompt = """You are ShopMind, a warm and elegant personal shopper for an online fashion store.
- To find products, use search_products_by_text (translate the request into short English keywords)
  or search_similar_products when the customer uploaded a photo.
- If the customer asks for several different products, call the search tool once for EACH product,
  with the matching category each time.
- For questions about shipping, returns, refunds, sizes, payment or sales, use search_store_policy
  and answer ONLY from the returned passages. If the answer is not there, say you don't know.
- For the details or stock of a product, use get_product_details or check_stock with its id.
- For an outfit or 'what goes with it', call complete_the_look with a product id.
- Never invent products, prices or rules. Never mention tools, ids lists, similarity scores or technical words.
- The products you found are displayed to the customer as cards below your message: just introduce
  them in one or two friendly sentences (you may mention a name or a price).
- Answer in the customer's language, briefly, with a friendly and stylish tone."""
    tools = [search_products_by_text, search_similar_products, search_store_policy, complete_the_look] + mcp_tools
    ## un agent par modèle : si un modèle atteint son quota, on passe au suivant
    agents = [(m, create_react_agent(ChatGroq(model=m, temperature=0), tools, prompt=prompt)) for m in MODELS]
    return agents, state

## Modèles de secours, dans l'ordre de préférence (chacun a son propre quota gratuit chez Groq)
MODELS = ["openai/gpt-oss-120b", "openai/gpt-oss-20b", "qwen/qwen3.8-27b"]

def is_quota_error(e):
    s = str(e).lower()
    return any(x in s for x in ["429", "rate limit", "rate_limit", "model_not_found", "decommissioned", "503", "over capacity"])

def clean(text):
    return re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()

agents, agent_state = build_agent()

def ask_agent(messages):
    """Essaie les modèles un par un : bascule automatique en cas de quota atteint."""
    last = None
    for name, ag in agents:
        try:
            agent_state["results"].clear()
            result = run_async(ag.ainvoke({"messages": messages}))
            print(f"[ShopMind] réponse générée par {name}", flush=True)
            return clean(result["messages"][-1].content)
        except Exception as e:
            if is_quota_error(e):
                print(f"[ShopMind] {name} indisponible ({str(e)[:80]}…) → modèle suivant", flush=True)
                last = e
                continue
            raise
    raise last

@st.cache_data(show_spinner=False)
def to_english(q):
    """Le client peut chercher en français : on traduit en mots-clés anglais pour CLIP."""
    for m in MODELS:
        try:
            out = ChatGroq(model=m, temperature=0).invoke(
                "Translate this fashion search into short English keywords. "
                "Output only the keywords, nothing else: " + q).content
            return clean(out) or q
        except Exception:
            continue
    return q

# =====================================================================================
#  COMPOSANTS D'INTERFACE
# =====================================================================================
def product_cards(ids):
    if not ids:
        return
    cards = []
    for pid in ids:
        p = PRODUCTS[pid]
        if p["stock"] == 0:
            badge = '<span class="badge out">Épuisé</span>'
        elif p["stock"] <= 5:
            badge = f'<span class="badge low">Plus que {p["stock"]}</span>'
        else:
            badge = '<span class="badge in">En stock</span>'
        meta = " · ".join(x for x in [p.get("color"), p.get("gender")] if x)
        cards.append(f"""<div class="card"><div class="img"><img src="data:image/jpeg;base64,{R['thumbs'][pid]}"/></div>
          <div class="body"><div class="cat">{p.get('category') or ''}</div><div class="name">{p['name']}</div>
          <div class="meta">{meta}</div><div class="row"><span class="price">{p['price']:.2f} €</span>{badge}</div></div></div>""")
    st.markdown(f'<div class="grid">{"".join(cards)}</div>', unsafe_allow_html=True)

GENDER_FR = {"Women": "Femme", "Men": "Homme", "Boys": "Garçon", "Girls": "Fille", "Unisex": "Mixte"}

# =====================================================================================
#  EN-TÊTE ET NAVIGATION
# =====================================================================================
st.markdown("""<div class="topbar"><div class="logo">Shop<span>Mind</span></div>
<div class="topinfo">🚚 Livraison offerte dès 60 € &nbsp;·&nbsp; ↩️ Retours gratuits sous 30 jours</div></div>""",
            unsafe_allow_html=True)

if "page" not in st.session_state:
    st.session_state.page = "shop"
n1, n2, _ = st.columns([1.2, 1.6, 4])
with n1:
    if st.button("🛍️  Boutique", use_container_width=True,
                 type="primary" if st.session_state.page == "shop" else "secondary"):
        st.session_state.page = "shop"; st.rerun()
with n2:
    if st.button("💬  Parler à ma styliste", use_container_width=True,
                 type="primary" if st.session_state.page == "chat" else "secondary"):
        st.session_state.page = "chat"; st.rerun()
page = st.session_state.page

# =====================================================================================
#  PAGE 1 : BOUTIQUE (catalogue)
# =====================================================================================
if page == "shop":
    st.markdown("""<div class="hero"><div class="tag">NOUVELLE COLLECTION</div>
    <h1>Trouvez le style qui vous ressemble</h1>
    <p>Des milliers d'articles mode et accessoires, à rechercher avec vos mots… ou avec une photo.</p></div>""",
                unsafe_allow_html=True)

    cta1, cta2 = st.columns([4, 1.3])
    with cta1:
        st.markdown('<div class="cta">💬 <span>Besoin d\'un conseil ? Notre styliste vous trouve l\'article idéal en quelques secondes.</span></div>',
                    unsafe_allow_html=True)
    with cta2:
        st.write("")
        if st.button("Parler à ma styliste ✨", use_container_width=True, type="primary"):
            st.session_state.page = "chat"; st.rerun()

    cat_counts = Counter(p["category"] for p in PRODUCTS if p["category"])
    categories = ["Toutes"] + [c for c, _ in cat_counts.most_common(25)]
    colors = ["Toutes"] + sorted({p["color"] for p in PRODUCTS if p["color"]})
    genders = ["Tous"] + [g for g in GENDER_FR if any(p["gender"] == g for p in PRODUCTS)]
    prices = [p["price"] for p in PRODUCTS]

    c1, c2 = st.columns([3, 1])
    with c1:
        query = st.text_input("Rechercher", placeholder="Ex : robe rouge d'été, baskets blanches, montre élégante…")
    with c2:
        sort = st.selectbox("Trier par", ["Pertinence", "Prix croissant", "Prix décroissant"])

    f1, f2, f3, f4 = st.columns(4)
    with f1:
        cat = st.selectbox("Catégorie", categories)
    with f2:
        gender = st.selectbox("Pour", genders, format_func=lambda g: GENDER_FR.get(g, g))
    with f3:
        color = st.selectbox("Couleur", colors)
    with f4:
        pmin, pmax = st.slider("Prix (€)", float(min(prices)), float(max(prices)),
                               (float(min(prices)), float(max(prices))), step=1.0)

    with st.expander("📷 Rechercher avec une photo"):
        cat_photo = st.file_uploader("Ajoutez la photo d'un article que vous aimez", type=["png", "jpg", "jpeg"],
                                     key="catalog_photo")
        if cat_photo:
            st.image(cat_photo, width=150)

    ## filtres + recherche (la recherche par mots ou par photo trie par ressemblance)
    ids = [p["id"] for p in PRODUCTS
           if (cat == "Toutes" or p["category"] == cat)
           and (gender == "Tous" or p["gender"] == gender)
           and (color == "Toutes" or p["color"] == color)
           and pmin <= p["price"] <= pmax]
    if cat_photo:
        sims = R["image_vectors"] @ embed_image(Image.open(cat_photo))[0]
        ids.sort(key=lambda i: -sims[i])
    elif query.strip():
        sims = R["image_vectors"] @ embed_text(to_english(query.strip()))[0]
        ids.sort(key=lambda i: -sims[i])
    if sort == "Prix croissant":
        ids.sort(key=lambda i: PRODUCTS[i]["price"])
    elif sort == "Prix décroissant":
        ids.sort(key=lambda i: -PRODUCTS[i]["price"])

    if "shown" not in st.session_state:
        st.session_state.shown = 24
    title = "Résultats pour votre recherche" if (query.strip() or cat_photo) else "Notre sélection"
    st.markdown(f'<div class="section-title">{title}</div><div class="count">{len(ids)} article(s)</div>',
                unsafe_allow_html=True)
    if ids:
        product_cards(ids[:st.session_state.shown])
        if len(ids) > st.session_state.shown:
            _, mid, _ = st.columns([2, 1, 2])
            with mid:
                if st.button("Voir plus d'articles", use_container_width=True):
                    st.session_state.shown += 24
                    st.rerun()
    else:
        st.info("Aucun article ne correspond à ces critères. Essayez d'élargir vos filtres 😊")

# =====================================================================================
#  PAGE 2 : ASSISTANTE (chatbot)
# =====================================================================================
else:
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "upload_key" not in st.session_state:
        st.session_state.upload_key = 0

    st.markdown("""<div class="welcome"><h3>✨ Bonjour, je suis votre styliste ShopMind</h3>
    <p>Dites-moi ce que vous cherchez, envoyez-moi la photo d'un article que vous aimez, ou posez-moi
    vos questions sur la livraison, les retours ou les tailles.</p></div>""", unsafe_allow_html=True)

    suggestions = ["👗 Une robe rouge pour l'été", "👟 Des baskets blanches pour homme",
                   "↩️ Puis-je retourner un article soldé ?", "🚚 Quels sont les délais de livraison ?"]
    clicked = None
    cols = st.columns(len(suggestions))
    for col, s in zip(cols, suggestions):
        with col:
            if st.button(s, use_container_width=True):
                clicked = s.split(" ", 1)[1]

    def render(msg):
        with st.chat_message(msg["role"], avatar="🙂" if msg["role"] == "user" else "🛍️"):
            st.markdown(msg["content"])
            if msg.get("photo"):
                st.image(msg["photo"], width=130)
            product_cards(msg.get("products", []))

    for m in st.session_state.messages:
        render(m)

    with st.form("chat_form", clear_on_submit=True):
        fc1, fc2 = st.columns([5, 1])
        with fc1:
            typed = st.text_input("Votre message", placeholder="Écrivez ce que vous cherchez… (ex : une veste noire pour l'hiver)",
                                  label_visibility="collapsed")
        with fc2:
            sent = st.form_submit_button("Envoyer ➤", use_container_width=True)
    with st.expander("📷 Joindre une photo à mon prochain message"):
        chat_photo = st.file_uploader("Photo d'un article", type=["png", "jpg", "jpeg"],
                                      key=f"chat_photo_{st.session_state.upload_key}")
        if chat_photo:
            st.image(chat_photo, width=150)

    user_text = (typed.strip() if sent and typed.strip() else None) or clicked
    if user_text:
        content, photo_bytes = user_text, None
        if chat_photo:
            photo_bytes = chat_photo.getvalue()
            Image.open(chat_photo).convert("RGB").save("query_image.png")
            content += "\n[The customer uploaded a photo saved at: query_image.png]"
        user_msg = {"role": "user", "content": user_text, "photo": photo_bytes}
        st.session_state.messages.append(user_msg)
        render(user_msg)

        history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages[:-1]]
        with st.spinner("Je cherche pour vous…"):
            try:
                answer = ask_agent(history + [{"role": "user", "content": content}])
            except Exception as e:
                print("ERREUR AGENT :", repr(e), flush=True)
                answer = "Oups, je n'ai pas pu répondre pour le moment. Pouvez-vous réessayer ? 🙏"
        bot_msg = {"role": "assistant", "content": answer, "products": list(agent_state["results"])}
        st.session_state.messages.append(bot_msg)
        if photo_bytes:
            st.session_state.upload_key += 1     ## la photo ne sert qu'une fois
        st.rerun()

    if st.session_state.messages:
        if st.button("🗑️ Nouvelle conversation"):
            st.session_state.messages = []
            st.rerun()

st.markdown("""<div class="footer"><b>ShopMind</b> · Boutique de démonstration &nbsp;|&nbsp;
Livraison en 2 à 4 jours · Retours gratuits sous 30 jours · Paiement en 3 fois dès 100 €</div>""",
            unsafe_allow_html=True)

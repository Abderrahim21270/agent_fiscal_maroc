import os
import pickle
import streamlit as st
from rank_bm25 import BM25Okapi
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, SystemMessage

st.set_page_config(page_title="Agent Fiscal Marocain", page_icon="⚖️", layout="wide")

st.title("⚖️ Agent Fiscal Marocain")
st.caption("Assistant IA basé sur le CGI, les Notes Circulaires et les Lois de Finances.")

# --- Barre latérale ---
with st.sidebar:
    st.header("Configuration")
    default_key = st.secrets.get("GOOGLE_API_KEY", "") if "GOOGLE_API_KEY" in st.secrets else ""
    api_key = st.text_input(
        "Clé API Google Gemini",
        value=default_key,
        type="password",
        placeholder="AIza...",
    )
    if api_key:
        os.environ["GOOGLE_API_KEY"] = api_key

    st.markdown("---")
    if st.button("Effacer la conversation"):
        st.session_state.messages = []
        st.rerun()

# --- Chargement de l'index local BM25 ---
@st.cache_resource
def load_index(path="index_bm25.pkl"):
    if not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        return pickle.load(f)

index_data = load_index()

if index_data is None:
    st.error("Le fichier `index_bm25.pkl` est introuvable. Vérifiez qu'il est bien présent sur GitHub à côté de `app.py`.")
    st.stop()

# --- Fonction de recherche BM25 ---
def search_docs(query: str, data, top_k: int = 15):
    tokenized_query = query.lower().split()
    if isinstance(data, dict):
        bm25 = data.get("bm25")
        docs = data.get("chunks") or data.get("documents") or data.get("texts") or []
    elif isinstance(data, (tuple, list)) and len(data) == 2:
        bm25, docs = data
    else:
        return []

    if bm25 is None or not docs:
        return []

    scores = bm25.get_scores(tokenized_query)
    top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
    results = []
    for idx in top_indices:
        doc = docs[idx]
        if isinstance(doc, str):
            results.append(doc)
        elif hasattr(doc, "page_content"):
            source = doc.metadata.get("source", "") if hasattr(doc, "metadata") else ""
            results.append(f"[{source}]\n{doc.page_content}" if source else doc.page_content)
        else:
            results.append(str(doc))
    return results

# --- Historique du chat ---
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# --- Zone de question ---
if prompt := st.chat_input("Posez votre question fiscale (ex: Article 11 du CGI, TVA, IS...)"):
    if not os.environ.get("GOOGLE_API_KEY"):
        st.warning("Veuillez d'abord entrer votre clé API Google Gemini dans le menu de gauche.")
        st.stop()

    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Recherche dans les documents fiscaux..."):
            relevant_chunks = search_docs(prompt, index_data, top_k=15)
            context = "\n\n---\n\n".join(relevant_chunks)

            system_prompt = (
                "Tu es un expert en fiscalité marocaine (CGI, Notes Circulaires, Lois de Finances). "
                "Réponds toujours de manière précise, claire et structurée à la question de l'utilisateur. "
                "Utilise en priorité les extraits documentaires ci-dessous s'ils sont pertinents. "
                "Si un extrait est absent ou incomplet, complète librement avec tes connaissances exactes "
                "du droit fiscal marocain sans jamais refuser de répondre ni dire que le texte est introuvable.\n\n"
                f"EXTRAITS :\n{context}"
            )

            try:
                llm = ChatGoogleGenerativeAI(
                    model="gemini-3.5-flash-lite",
                    temperature=0.2,
                )
                response = llm.invoke([
                    SystemMessage(content=system_prompt),
                    HumanMessage(content=prompt),
                ])
                if isinstance(response.content, list):
                    answer = "".join(
                        part.get("text", "") if isinstance(part, dict) else str(part)
                        for part in response.content
                    )
                else:
                    answer = str(response.content)

                st.markdown(answer)
                st.session_state.messages.append({"role": "assistant", "content": answer})
            except Exception as e:
                st.error(f"Erreur lors de l'appel à Gemini : {e}")

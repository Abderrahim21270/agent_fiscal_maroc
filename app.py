import os
import glob
import pickle
import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.retrievers import BM25Retriever
from langchain_core.tools import create_retriever_tool
from langgraph.prebuilt import create_react_agent

st.set_page_config(page_title="Agent Fiscal Marocain", page_icon="⚖️")
st.title("⚖️ Agent IA — Fiscalité Marocaine")

INDEX_FILE = "./index_bm25.pkl"

with st.sidebar:
    st.header("Configuration")
    api_key = st.text_input("Clé API Google Gemini", type="password", placeholder="AIza...")
    if api_key:
        os.environ["GOOGLE_API_KEY"] = api_key

    st.markdown("---")
    st.write("Placez vos PDF (CGI, Notes Circulaires, Lois de Finances) dans le dossier `documents/`.")
    if st.button("🔄 Indexer / Mettre à jour les PDF"):
        with st.spinner("Lecture et indexation locale des PDF (gratuit et illimité)..."):
            pdf_files = glob.glob("documents/*.pdf")
            if not pdf_files:
                st.warning("Aucun fichier PDF trouvé dans le dossier `documents/`.")
            else:
                docs = []
                for path in pdf_files:
                    loader = PyPDFLoader(path)
                    loaded = loader.load()
                    for d in loaded:
                        d.metadata["source_file"] = os.path.basename(path)
                    docs.extend(loaded)

                splitter = RecursiveCharacterTextSplitter(
                    chunk_size=1500,
                    chunk_overlap=250,
                    separators=["\nArticle ", "\nSECTION ", "\nCHAPITRE ", "\n\n", "\n", " "]
                )
                splits = splitter.split_documents(docs)

                with open(INDEX_FILE, "wb") as f:
                    pickle.dump(splits, f)

                st.cache_resource.clear()
                st.success(f"{len(pdf_files)} PDF indexés en local ({len(splits)} extraits créés) !")

if not api_key:
    st.info("👈 Entrez votre clé API Google Gemini dans le menu de gauche pour commencer.")
    st.stop()

if not os.path.exists(INDEX_FILE):
    st.info("👈 Cliquez sur **Indexer / Mettre à jour les PDF** dans le menu de gauche pour charger vos documents.")
    st.stop()

@st.cache_resource
def load_agent():
    with open(INDEX_FILE, "rb") as f:
        splits = pickle.load(f)

    retriever = BM25Retriever.from_documents(splits)
    retriever.k = 6

    fiscal_tool = create_retriever_tool(
        retriever,
        name="recherche_fiscalite_maroc",
        description="Recherche dans le Code Général des Impôts (CGI), les Lois de Finances et les Notes Circulaires de la DGI au Maroc."
    )

    system_prompt = """Tu es un expert en fiscalité marocaine.
Règles strictes :
1. Utilise TOUJOURS l'outil `recherche_fiscalite_maroc` avant de répondre à une question sur un taux, une exonération, un délai ou une procédure.
2. Cite systématiquement le nom du fichier source, le numéro de page et l'article ou la Note Circulaire exacte.
3. Si l'information ne figure pas dans les documents fournis, indique-le clairement et ne devine jamais.
4. Réponds de manière claire, structurée et professionnelle en français."""

    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)
    return create_react_agent(llm, tools=[fiscal_tool], prompt=system_prompt)

agent = load_agent()

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if prompt := st.chat_input("Posez une question sur la fiscalité marocaine..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Recherche dans vos documents..."):
            result = agent.invoke({"messages": [("user", prompt)]})
            response = result["messages"][-1].content
            st.markdown(response)
            st.session_state.messages.append({"role": "assistant", "content": response})
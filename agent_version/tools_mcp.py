import requests
from bs4 import BeautifulSoup
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_core.tools import tool
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from rouge_score import rouge_scorer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# Configurações globais
DB_PERSIST_DIRECTORY = 'db_chroma_poemas'
EMBEDDING_MODEL_NAME = "neuralmind/bert-base-portuguese-cased"

class ResourceContainer:
    def __init__(self):
        self.embeddings = None
        self.vectordb = None
        self._is_initialized = False

    def initialize(self):
        """Carrega os modelos pesados apenas quando a API iniciar."""
        if self._is_initialized:
            print("⚠️ Recursos já estavam carregados.")
            return

        print("🔄 [SYSTEM] Carregando Modelo de Embeddings (BERT)...")
        self.embeddings = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL_NAME,
            model_kwargs={'device': 'cpu'}
        )
        
        print(f"🔄 [SYSTEM] Conectando ao Banco Vetorial ({DB_PERSIST_DIRECTORY})...")
        self.vectordb = Chroma(
            persist_directory=DB_PERSIST_DIRECTORY,
            embedding_function=self.embeddings
        )
        self._is_initialized = True
        print("✅ [SYSTEM] Recursos carregados com sucesso!")

# Instância global (mas vazia inicialmente)
resources = ResourceContainer()

# --- Ferramentas MCP ---

@tool
def search_inspiration_tool(keywords: list[str]) -> dict:
    """Busca inspiração e garante que o DB esteja carregado."""
    # Garante que temos recursos antes de usar
    if not resources._is_initialized:
        resources.initialize()

    query = " ".join(keywords)
    print(f"--- TOOL: Buscando inspiração para: {query} ---")
    
    # 1. Scraing (Lógica simplificada para brevidade, igual anterior)
    search_terms = "%20".join(keywords)
    url = f"https://www.pensador.com/busca.php?q={search_terms}"
    documents = []
    
    try:
        headers = {'User-Agent': 'Mozilla/5.0'}
        response = requests.get(url, headers=headers, timeout=5)
        if response.status_code == 200:
            soup = BeautifulSoup(response.text, 'html.parser')
            thought_cards = soup.find_all(class_='thought-card')
            for card in thought_cards:
                phrase = card.find(class_='frase')
                author = card.find(class_='autor')
                if phrase and author:
                    text = ' '.join(phrase.get_text(strip=True).split())
                    auth_text = ' '.join(author.get_text(strip=True).split('\n')[0].split())
                    doc = Document(page_content=text, metadata={'Autor': auth_text, 'source': url})
                    documents.append(doc)
    except Exception as e:
        print(f"Erro no scraping: {e}")

    # 2. Atualiza VectorDB
    if documents and resources.vectordb:
        existing_docs = resources.vectordb.get(include=["documents"])['documents']
        new_unique = [d for d in documents if d.page_content not in existing_docs]
        if new_unique:
            splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
            chunks = splitter.split_documents(new_unique)
            resources.vectordb.add_documents(chunks)

    # 3. Busca
    if resources.vectordb:
        retriever = resources.vectordb.as_retriever(search_kwargs={"k": 1})
        docs = retriever.invoke(query)
        if docs:
            return {"poema_base": docs[0].page_content, "autor": docs[0].metadata.get('Autor', 'Desconhecido')}
    
    return {"poema_base": "Nenhum encontrado", "autor": "Desconhecido"}

@tool
def calculate_metrics_tool(reference: str, candidate: str) -> dict:
    """Calcula métricas matemáticas."""
    if not resources._is_initialized:
        resources.initialize()

    # Similaridade
    emb_ref = resources.embeddings.embed_query(reference)
    emb_can = resources.embeddings.embed_query(candidate)
    similarity = cosine_similarity([emb_ref], [emb_can])[0][0]

    # BLEU/ROUGE (Simplificado)
    smoother = SmoothingFunction()
    bleu = sentence_bleu([reference.split()], candidate.split(), smoothing_function=smoother.method1)
    
    scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
    rouge = scorer.score(reference, candidate)['rougeL'].fmeasure

    return {"similarity": float(similarity), "bleu": float(bleu), "rougeL": float(rouge)}
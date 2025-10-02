import requests
from bs4 import BeautifulSoup
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser, StrOutputParser
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from rouge_score import rouge_scorer
from sklearn.metrics.pairwise import cosine_similarity
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from contextlib import asynccontextmanager
import uvicorn
import numpy as np
import math


# --- CONSTANTES DE CONFIGURAÇÃO ---
DB_PERSIST_DIRECTORY = 'db_chroma_poemas'
EMBEDDING_MODEL_NAME = "neuralmind/bert-base-portuguese-cased"
GEMINI_API_KEY = "AIzaSyD8IlWdi4_WkryQ8dyx6blL7WdeurYJgUI"
GEMINI_MODEL_NAME = "gemini-2.5-flash"

# --- VARIÁVEIS GLOBAIS DA APLICAÇÃO ---
# Serão inicializadas uma vez no lifespan
embeddings = None
vectordb = None
llm = None
generation_chain = None
evaluation_chain = None
impression_chain = None
rule_validation_chain = None

# --- MODELOS PYDANTIC (ENTRADAS E SAÍDAS DA API) ---

class PoemRequest(BaseModel):
    keywords: list[str]

class PoemResponse(BaseModel):
    poema_gerado: str
    poema_referencia: str
    autor_referencia: str

class EvaluationRequest(BaseModel):
    keywords: list[str]

class PoemEvaluationOutput(BaseModel):
    presenca: int
    distancia: int
    potencial_rima: int
    figura_de_som: int
    complexidade_lexical: int
    total: int

class PoemGenerationOutput(BaseModel):
    poema_gerado: str
    poema_base: str
    autor: str

class FullEvaluationResponse(BaseModel):
    geracao: PoemGenerationOutput
    avaliacao: PoemEvaluationOutput

class ImpressionRequest(BaseModel):
    poema_gerado: str
    poema_base: str
    autor: str
    avaliacao_tecnica: int

class ImpressionOutput(BaseModel):
    originalidade: int
    variedade_lexical: int
    numero_de_versos: int
    clareza_semantica: int
    criatividade: int

class FinalScoreResponse(BaseModel):
    avaliacao_impressao: ImpressionOutput
    total_impressao: int
    total_final: int

class SpecialRuleRequest(BaseModel):
    poema_gerado: str
    poema_base: str
    autor: str
    avaliacao_tecnica: int
    keywords: list[str]
    regra_especial: str

class RuleValidationOutput(BaseModel):
    regra_respeitada: bool

class FinalScoreWithRuleResponse(BaseModel):
    avaliacao_impressao: ImpressionOutput
    regra_respeitada: bool
    total_impressao: int
    total_final: int


# --- FUNÇÕES DE LÓGICA (SCRAPING, BUSCA, ETC.) ---

def get_embedding_model():
    print("Inicializando modelo de embedding...")
    model_kwargs = {'device': 'cpu'}
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL_NAME,
        model_kwargs=model_kwargs
    )

def create_or_load_vector_store(embedding_function):
    print(f"Carregando banco de dados vetorial de '{DB_PERSIST_DIRECTORY}'...")
    return Chroma(
        persist_directory=DB_PERSIST_DIRECTORY,
        embedding_function=embedding_function
    )

def scrape_and_create_documents(url: str):
    print(f"Fazendo scraping de novos poemas em '{url}'...")
    documents = []
    try:
        headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/58.0.3029.110 Safari/537.36'}
        response = requests.get(url, headers=headers, timeout=10)
        response.raise_for_status()
        soup = BeautifulSoup(response.text, 'html.parser')
        thought_cards = soup.find_all(class_='thought-card')
        
        for card in thought_cards:
            phrase_tag = card.find(class_='frase')
            author_tag = card.find(class_='autor')
            if phrase_tag and author_tag:
                doc = Document(
                    page_content=' '.join(phrase_tag.get_text(strip=True).split()),
                    metadata={'Autor': ' '.join(author_tag.get_text(strip=True).split('\n')[0].split()), 'source': url}
                )
                documents.append(doc)
        return documents
    except Exception as e:
        print(f"Erro no scraping: {e}")
        return []

def update_vector_store(db, new_documents):
    if not new_documents: return
    existing_docs_data = db.get(include=["documents"])
    existing_contents = set(existing_docs_data.get('documents') or [])
    unique_docs = [doc for doc in new_documents if doc.page_content not in existing_contents]
    if not unique_docs:
        # print("Todos os poemas encontrados já existem no banco de dados.")
        return
    print(f"Adicionando {len(unique_docs)} poemas únicos ao banco de dados.")
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = text_splitter.split_documents(unique_docs)
    db.add_documents(chunks)

def find_base_poem(input_dict: dict) -> dict:
    keywords = input_dict["keywords"]
    query = " ".join(keywords)
    search_terms = "%20".join(keywords)
    target_url = f"https://www.pensador.com/busca.php?q={search_terms}"
    
    scraped_documents = scrape_and_create_documents(target_url)
    if scraped_documents:
        update_vector_store(vectordb, scraped_documents)
        
    retriever = vectordb.as_retriever(search_kwargs={"k": 1})
    top_document = retriever.invoke(query)
    
    if not top_document:
        raise HTTPException(status_code=404, detail="Nenhum poema de referência encontrado.")
        
    return {
        "poema_base": top_document[0].page_content,
        "autor": top_document[0].metadata.get('Autor', 'Desconhecido')
    }

def calculate_semantic_distance(keywords: list[str]) -> dict:
    if len(keywords) < 2: return {"score": 5, "description": "N/A"}
    vecs = np.array(embeddings.embed_documents(keywords))
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    avg_similarity = np.mean(np.dot(vecs, vecs.T)[np.triu_indices(len(keywords), k=1)])
    score = int(np.interp(avg_similarity, [0, 1], [1, 10]))
    description = "alta coesão" if avg_similarity > 0.6 else "alta originalidade"
    return {"score": score, "description": description}

# --- NOVAS FUNÇÕES PARA CÁLCULO DE MÉTRICAS NO LOG ---
def calculate_metrics_for_log(reference: str, candidate: str) -> dict:
    """Calcula um conjunto de métricas para serem exibidas no log."""
    try:
        embedding_vectors = embeddings.embed_documents([reference, candidate])
        similarity = cosine_similarity([embedding_vectors[0]], [embedding_vectors[1]])[0][0]
    except Exception:
        similarity = "Erro"

    # BLEU Score
    try:
        ref_tokens = [reference.split()]
        can_tokens = candidate.split()
        smoother = SmoothingFunction()
        bleu = sentence_bleu(ref_tokens, can_tokens, smoothing_function=smoother.method1)
    except Exception:
        bleu = "Erro"
    
    # ROUGE Score
    try:
        scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
        rouge_scores = scorer.score(reference, candidate)
        rougeL = rouge_scores['rougeL'].fmeasure
    except Exception:
        rougeL = "Erro"

    return {
        "semantic_similarity": similarity,
        "bleu": bleu,
        "rougeL": rougeL
    }

# --- CONFIGURAÇÃO DA API E LIFESPAN ---

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Gerencia o ciclo de vida da aplicação (startup e shutdown)."""
    global embeddings, vectordb, llm, generation_chain, evaluation_chain, impression_chain, rule_validation_chain
    print("Iniciando a API...")
    
    # 1. Carrega modelos e DB
    embeddings = get_embedding_model()
    vectordb = create_or_load_vector_store(embeddings)
    llm = ChatGoogleGenerativeAI(model=GEMINI_MODEL_NAME, google_api_key=GEMINI_API_KEY,
                                 model_kwargs={"temperature": 0.7})

    # 2. Define e monta as cadeias LangChain
    
    # CADEIA 1: Geração
    generation_prompt = PromptTemplate.from_template(
        "Você é um poeta. Crie um poema curto (4-8 versos) em português, inspirado no tema e estilo do poema e autor abaixo.\n"
        "NÃO copie o poema original.\n\n"
        "Poema de Inspiração: \"{poema_base}\"\nAutor: {autor}\n\nSeu novo poema:"
    )
    poem_generator_runnable = (RunnableLambda(lambda x: x['base_info']) | generation_prompt | llm | StrOutputParser())
    generation_chain = (
        RunnablePassthrough.assign(base_info=RunnableLambda(find_base_poem)) |
        {"poema_gerado": poem_generator_runnable, "poema_base": lambda x: x["base_info"]["poema_base"], "autor": lambda x: x["base_info"]["autor"]}
    )

    # CADEIA 2: Avaliação técnica
    evaluation_parser = JsonOutputParser(pydantic_object=PoemEvaluationOutput)
    evaluation_prompt = PromptTemplate(
        template="""Você é um crítico literário. Avalie o "Poema Gerado" com base nas "Palavras-Chave" e nos critérios abaixo.
Sua resposta DEVE ser um objeto JSON.

Palavras-Chave: {keywords}
Poema Gerado: {poema_gerado}
Contexto de Distância: A pontuação para as palavras-chave é {distance_score}/10, indicando {distance_description}.

Critérios de Avaliação:
1. presenca (1-5): Presença e integração das palavras-chave ou sinônimos no poema.
2. distancia (1-10): Apenas reporte o valor pré-calculado: {distance_score}.
3. potencial_rima (1-5): Qualidade e criatividade das rimas no poema gerado.
4. figura_de_som (1-5): Presença de aliteração ou assonância nas palavras-chave originais.
5. complexidade_lexical (1-5): Riqueza do vocabulário no poema gerado.
6. total (5-30): Some todos os critérios anteriores.

{format_instructions}""",
        input_variables=["poema_gerado", "keywords", "distance_score", "distance_description"],
        partial_variables={"format_instructions": evaluation_parser.get_format_instructions()}
    )
    evaluation_chain = evaluation_prompt | llm | evaluation_parser

    # CADEIA 3: Avaliação de Impressão Final
    impression_parser = JsonOutputParser(pydantic_object=ImpressionOutput)
    impression_prompt = PromptTemplate(
        template="""Você é um jurado de um concurso de poesia. Sua tarefa é avaliar a "Impressão Final" do "Poema Gerado".
Use o "Poema de Inspiração" como referência para o critério de originalidade.
Sua resposta DEVE ser um objeto JSON.

Poema de Inspiração: "{poema_base}" (Autor: {autor})
Poema para Avaliação: "{poema_gerado}"

Critérios de Avaliação da Impressão:
1. originalidade (1-5): Avalie o quão original é o poema. Penalize se for uma cópia da inspiração. (1=cópia, 5=original).
2. variedade_lexical (1-5): Analise a repetição de palavras. (1=repetitivo, 5=variado).
3. numero_de_versos (1-5): Conte as linhas. O ideal é entre 3 e 6 versos. (1=fora do ideal, 5=dentro do ideal).
4. clareza_semantica (1-5): Verifique se o poema faz sentido. (1=incoerente, 5=claro).
5. criatividade (1-5): Dê uma nota para o uso de metáforas ou imagens sensoriais. (1=literal, 5=muito criativo).

{format_instructions}""",
        input_variables=["poema_gerado", "poema_base", "autor"],
        partial_variables={"format_instructions": impression_parser.get_format_instructions()}
    )
    impression_chain = impression_prompt | llm | impression_parser

    # CADEIA 4: Validação da Regra Especial
    rule_parser = JsonOutputParser(pydantic_object=RuleValidationOutput)
    rule_prompt = PromptTemplate(
        template="""Você é um juiz rigoroso. Sua tarefa é avaliar se o "Poema Gerado" obedeceu à "Regra Especial" em relação às "Palavras-Chave".
Responda APENAS com um objeto JSON.

Palavras-Chave: {keywords}
Regra Especial: "{regra_especial}"
Poema Gerado:
"{poema_gerado}"

Análise: A regra foi respeitada? Responda 'true' se sim, 'false' se não.

{format_instructions}""",
        input_variables=["poema_gerado", "keywords", "regra_especial"],
        partial_variables={"format_instructions": rule_parser.get_format_instructions()}
    )
    rule_validation_chain = rule_prompt | llm | rule_parser

    print("API pronta para receber requisições.")
    yield
    print("Encerrando a API...")

app = FastAPI(lifespan=lifespan)

# --- ENDPOINTS DA API ---

@app.post("/generate_poem", response_model=PoemResponse, tags=["Geração Simples"])
def generate_poem_endpoint(request: PoemRequest):
    if len(request.keywords) != 3:
        raise HTTPException(status_code=400, detail="Forneça exatamente 3 palavras-chave.")
    
    result = generation_chain.invoke({"keywords": request.keywords})
    
    # --- LOG DE GROUND TRUTH E MÉTRICAS ---
    metrics = calculate_metrics_for_log(result["poema_base"], result["poema_gerado"])
    print("\n--- LOG DE AVALIAÇÃO ON-THE-FLY (generate_poem) ---")
    print(f"Keywords: {request.keywords}")
    print(f"Poema Base (Inspiração): \"{result['poema_base']}\"")
    print(f"Poema Gerado (Candidato): \"{result['poema_gerado']}\"")
    print("-" * 20 + " Métricas vs Inspiração " + "-" * 20)
    print(f"  - Similaridade Semântica com a base: {metrics['semantic_similarity']:.4f}")
    print(f"  - BLEU Score vs base: {metrics['bleu']:.4f}")
    print(f"  - ROUGE-L Score vs base: {metrics['rougeL']:.4f}")
    print("------------------------------------------------------\n")
    
    return PoemResponse(
        poema_gerado=result["poema_gerado"],
        poema_referencia=result["poema_base"],
        autor_referencia=result["autor"]
    )

@app.post("/evaluate_poem", response_model=FullEvaluationResponse, tags=["Geração com Avaliação Técnica"])
def evaluate_poem_endpoint(request: EvaluationRequest):
    keywords = request.keywords
    if not (0 < len(keywords) <= 3):
        raise HTTPException(status_code=400, detail="Forneça de 1 a 3 palavras-chave.")
    try:
        generation_output = generation_chain.invoke({"keywords": keywords})

        # --- LOG DE GROUND TRUTH E MÉTRICAS ---
        metrics = calculate_metrics_for_log(generation_output["poema_base"], generation_output["poema_gerado"])
        print("\n--- LOG DE AVALIAÇÃO ON-THE-FLY (evaluate_poem) ---")
        print(f"Keywords: {request.keywords}")
        print(f"Poema Base (Inspiração): \"{generation_output['poema_base']}\"")
        print(f"Poema Gerado (Candidato): \"{generation_output['poema_gerado']}\"")
        print("-" * 20 + " Métricas vs Inspiração " + "-" * 20)
        print(f"  - Similaridade Semântica com a base: {metrics['semantic_similarity']:.4f}")
        print(f"  - BLEU Score vs base: {metrics['bleu']:.4f}")
        print(f"  - ROUGE-L Score vs base: {metrics['rougeL']:.4f}")
        print("------------------------------------------------------\n")

        distance_info = calculate_semantic_distance(keywords)
        
        evaluation_input = {
            "poema_gerado": generation_output["poema_gerado"],
            "keywords": ", ".join(keywords),
            "distance_score": distance_info["score"],
            "distance_description": distance_info["description"]
        }
        evaluation_output_dict = evaluation_chain.invoke(evaluation_input)
        
        # Garante que o total seja calculado corretamente no backend
        scores = evaluation_output_dict.copy()
        scores.pop('total', None)
        evaluation_output_dict['total'] = sum(scores.values())

        evaluation_output = PoemEvaluationOutput(**evaluation_output_dict)
        
        return FullEvaluationResponse(
            geracao=PoemGenerationOutput(**generation_output),
            avaliacao=evaluation_output
        )
    except HTTPException as e:
        raise e
    except Exception as e:
        print(f"Erro inesperado no endpoint /evaluate_poem: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/calculate_impression", response_model=FinalScoreResponse, tags=["Avaliação Final e Pontuação"])
def calculate_impression_endpoint(request: ImpressionRequest):
    try:
        total_avaliacao_tecnica = request.avaliacao_tecnica
        impression_input = {
            "poema_gerado": request.poema_gerado,
            "poema_base": request.poema_base,
            "autor": request.autor
        }
        impression_output_dict = impression_chain.invoke(impression_input)
        impression_output = ImpressionOutput(**impression_output_dict)
        
        total_impressao = sum(impression_output_dict.values())
        total_final = total_avaliacao_tecnica * total_impressao
        
        return FinalScoreResponse(
            avaliacao_impressao=impression_output,
            total_impressao=total_impressao,
            total_final=total_final
        )
    except Exception as e:
        print(f"Erro inesperado no endpoint /calculate_impression: {e}")
        raise HTTPException(status_code=500, detail=f"Erro ao calcular a impressão: {e}")

@app.post("/calculate_final_score_with_rule", response_model=FinalScoreWithRuleResponse, tags=["Avaliação Final com Regra Especial"])
def calculate_final_score_with_rule_endpoint(request: SpecialRuleRequest):
    try:
        impression_input = {
            "poema_gerado": request.poema_gerado,
            "poema_base": request.poema_base,
            "autor": request.autor
        }
        impression_output_dict = impression_chain.invoke(impression_input)
        impression_output = ImpressionOutput(**impression_output_dict)
        total_impressao = sum(impression_output_dict.values())

        rule_input = {
            "poema_gerado": request.poema_gerado,
            "keywords": ", ".join(request.keywords),
            "regra_especial": request.regra_especial
        }
        rule_validation_output = rule_validation_chain.invoke(rule_input)
        rule_respected = rule_validation_output['regra_respeitada']

        total_avaliacao_tecnica = request.avaliacao_tecnica
        total_final = total_avaliacao_tecnica + total_impressao

        if not rule_respected:
            total_final = math.ceil(total_final / 2)

        return FinalScoreWithRuleResponse(
            avaliacao_impressao=impression_output,
            regra_respeitada=rule_respected,
            total_impressao=total_impressao,
            total_final=total_final
        )
    except Exception as e:
        print(f"Erro inesperado no endpoint /calculate_final_score_with_rule: {e}")
        raise HTTPException(status_code=500, detail=f"Erro ao calcular a pontuação final: {e}")


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)


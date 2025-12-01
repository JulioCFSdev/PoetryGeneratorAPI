import os
from typing import TypedDict, List
from dotenv import load_dotenv
from langgraph.graph import StateGraph, END
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser, StrOutputParser
from tools_mcp import search_inspiration_tool, calculate_metrics_tool

# Carrega variáveis de ambiente
load_dotenv()

# Configuração LLM
GEMINI_API_KEY = os.getenv("GOOGLE_API_KEY")
if not GEMINI_API_KEY:
    raise ValueError("Chave de API não encontrada no .env")

llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", google_api_key=GEMINI_API_KEY, temperature=0.7)

# --- 1. Definição do Estado ---
class CardGameScores(TypedDict):
    aderencia: int
    coerencia: int
    criatividade: int
    estetica: int
    emocao: int
    total: int

class AgentState(TypedDict):
    # Campos de Entrada/Saída comuns
    keywords: List[str]
    base_poem: str
    base_author: str
    generated_poem: str
    
    # Campos exclusivos da Avaliação
    metrics: dict 
    game_scores: CardGameScores 
    critique_feedback: str

# --- 2. Nós (Agentes) ---

def researcher_node(state: AgentState):
    print("\n🕵️  [Agente Pesquisador] Buscando cartas de inspiração...")
    # Correção: Passando dicionário
    result = search_inspiration_tool.invoke({"keywords": state["keywords"]})
    return {
        "base_poem": result["poema_base"],
        "base_author": result["autor"]
    }

def writer_node(state: AgentState):
    print(f"\n✍️  [Agente Escritor] Criando a carta...")
    
    template = """Você é um jogador de um Card Game de Poesia.
    
    Sua Missão: Escrever um poema curto (4-8 versos) usando as cartas (palavras-chave): {keywords}.
    
    Carta de Inspiração (Contexto):
    "{base_poem}" de {base_author}.
    
    O poema deve ser criativo e impactante para vencer a rodada.
    Poema:"""
    
    prompt = PromptTemplate.from_template(template)
    chain = prompt | llm | StrOutputParser()
    
    poem = chain.invoke({
        "keywords": ", ".join(state["keywords"]),
        "base_poem": state["base_poem"],
        "base_author": state["base_author"]
    })
    
    return {"generated_poem": poem}

def critic_node(state: AgentState):
    print("\n⚖️  [Agente Juiz] Calculando atributos da carta...")
    
    # Precisa de base_poem e generated_poem no state
    metrics = calculate_metrics_tool.invoke({
        "reference": state["base_poem"],
        "candidate": state["generated_poem"]
    })
    
    template = """Você é o Juiz Oficial do Jogo de Cartas Poético.
    Avalie o poema gerado com base nas palavras-chave originais e atribua notas de 0 a 10 para cada atributo.
    
    Palavras-chave (Prompt): {keywords}
    Poema Gerado: "{generated_poem}"
    
    Categorias de Avaliação:
    1. Aderência ao Prompt
    2. Coerência e Clareza
    3. Criatividade e Originalidade
    4. Qualidade Estética
    5. Emoção ou Imagética
    
    Saída OBRIGATÓRIA: Um JSON com os campos: 'aderencia', 'coerencia', 'criatividade', 'estetica', 'emocao' (inteiros 0-10) e 'comentario_juiz' (string).
    """
    
    parser = JsonOutputParser()
    chain = PromptTemplate.from_template(template) | llm | parser
    
    try:
        review = chain.invoke({
            "keywords": state["keywords"],
            "generated_poem": state["generated_poem"]
        })
        
        scores = {
            "aderencia": review.get("aderencia", 0),
            "coerencia": review.get("coerencia", 0),
            "criatividade": review.get("criatividade", 0),
            "estetica": review.get("estetica", 0),
            "emocao": review.get("emocao", 0),
        }
        scores["total"] = sum(scores.values())
        feedback = review.get("comentario_juiz", "Sem comentários.")
        
    except Exception as e:
        print(f"Erro no Juiz: {e}")
        scores = {"aderencia": 0, "coerencia": 0, "criatividade": 0, "estetica": 0, "emocao": 0, "total": 0}
        feedback = "Erro na avaliação."
        
    return {
        "game_scores": scores,
        "critique_feedback": feedback,
        "metrics": metrics
    }

# --- 3. Construção dos Grafos Separados ---

# WORKFLOW 1: GERAÇÃO (Pesquisador -> Escritor)
wf_gen = StateGraph(AgentState)
wf_gen.add_node("researcher", researcher_node)
wf_gen.add_node("writer", writer_node)
wf_gen.set_entry_point("researcher")
wf_gen.add_edge("researcher", "writer")
wf_gen.add_edge("writer", END)
app_generation = wf_gen.compile()

# WORKFLOW 2: AVALIAÇÃO (Apenas Crítico)
# Este workflow assume que o estado já vem preenchido com o poema gerado e a base
wf_eval = StateGraph(AgentState)
wf_eval.add_node("critic", critic_node)
wf_eval.set_entry_point("critic")
wf_eval.add_edge("critic", END)
app_evaluation = wf_eval.compile()
from typing import TypedDict, List, Optional
from langgraph.graph import StateGraph, END
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser, StrOutputParser
from tools_mcp import search_inspiration_tool, calculate_metrics_tool

# Configuração LLM
GEMINI_API_KEY = "AIzaSyDcT6qJc5Wq3n6jM77fB5sA8aohVLARhPI" 
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", google_api_key=GEMINI_API_KEY, temperature=0.7)

# --- 1. Definição do Estado do Workflow ---
class CardGameScores(TypedDict):
    aderencia: int
    coerencia: int
    criatividade: int
    estetica: int
    emocao: int
    total: int

class AgentState(TypedDict):
    keywords: List[str]
    base_poem: str
    base_author: str
    generated_poem: str
    metrics: dict # Métricas técnicas (BLEU/ROUGE) ainda úteis como dados extra
    game_scores: CardGameScores # Novas pontuações do jogo
    critique_feedback: str

# --- 2. Definição dos Agentes ---

# Nó 1: Pesquisador (Mantido igual, mas com a correção do dicionário)
def researcher_node(state: AgentState):
    print("\n🕵️  [Agente Pesquisador] Buscando cartas de inspiração...")
    result = search_inspiration_tool.invoke({"keywords": state["keywords"]})
    return {
        "base_poem": result["poema_base"],
        "base_author": result["autor"]
    }

# Nó 2: Escritor (Simplificado, sem feedback de loop)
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

# Nó 3: Crítico (TOTALMENTE NOVO - Juiz do Jogo)
def critic_node(state: AgentState):
    print("\n⚖️  [Agente Juiz] Calculando atributos da carta...")
    
    # 1. Calcula métricas técnicas (apenas para log/desempate técnico)
    metrics = calculate_metrics_tool.invoke({
        "reference": state["base_poem"],
        "candidate": state["generated_poem"]
    })
    
    # 2. Avaliação baseada nas 5 Categorias do Jogo
    template = """Você é o Juiz Oficial do Jogo de Cartas Poético.
    Avalie o poema gerado com base nas palavras-chave originais e atribua notas de 0 a 10 para cada atributo.
    
    Palavras-chave (Prompt): {keywords}
    Poema Gerado: "{generated_poem}"
    
    Categorias de Avaliação:
    1. Aderência ao Prompt: O poema tem relação clara com as palavras de entrada?
    2. Coerência e Clareza: O texto flui naturalmente e faz sentido?
    3. Criatividade e Originalidade: Transforma poucas palavras em algo novo?
    4. Qualidade Estética: Ritmo, sonoridade e beleza.
    5. Emoção ou Imagética: Desperta sentimento ou visualização?
    
    Saída OBRIGATÓRIA: Um JSON com os campos: 'aderencia', 'coerencia', 'criatividade', 'estetica', 'emocao' (todos inteiros 0-10) e um campo 'comentario_juiz' (string curta).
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
        scores["total"] = sum(scores.values()) # Total de 0 a 50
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

# --- 3. Construção do Grafo (Workflow Linear) ---

workflow = StateGraph(AgentState)

# Adiciona Nós
workflow.add_node("researcher", researcher_node)
workflow.add_node("writer", writer_node)
workflow.add_node("critic", critic_node)

# Define Arestas (Fluxo Direto: Pesquisa -> Escreve -> Avalia -> Fim)
workflow.set_entry_point("researcher")
workflow.add_edge("researcher", "writer")
workflow.add_edge("writer", "critic")
workflow.add_edge("critic", END) # Sem loop de repetição

app_workflow = workflow.compile()
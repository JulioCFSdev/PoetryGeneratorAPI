from fastapi import FastAPI, HTTPException
from contextlib import asynccontextmanager
from pydantic import BaseModel
import uvicorn
import sys

# Importa o workflow e as ferramentas
from graph_workflow import app_workflow
from tools_mcp import resources

# --- LIFESPAN: O Cérebro da Inicialização ---
@asynccontextmanager
async def lifespan(app: FastAPI):
    print("\n" + "="*50)
    print("🚀 INICIALIZANDO API POET CARD GAME...")
    print("="*50)
    
    # 1. Carrega o 'Heavy Lifting' (Embeddings e Banco Vetorial)
    try:
        resources.initialize()
    except Exception as e:
        print(f"❌ ERRO CRÍTICO ao carregar recursos: {e}")
        sys.exit(1) # Mata a aplicação se não conseguir carregar o DB
        
    print("✅ Recursos de IA carregados.")
    
    # 2. O Workflow já foi compilado na importação de graph_workflow, 
    # mas aqui garantimos que ele está pronto.
    print("✅ Workflow de Agentes pronto para batalha.")
    print("="*50 + "\n")
    
    yield # A aplicação roda aqui
    
    print("\n🛑 Encerrando API e liberando recursos...")

# --- Definição da APP ---
app = FastAPI(
    title="Poet Card Game API (Independent)",
    description="API Standalone para geração de cartas de poesia com avaliação de RPG.",
    lifespan=lifespan # Conecta o gerenciador de ciclo de vida
)

# --- Modelos de Dados (DTOs) ---
class AgentRequest(BaseModel):
    keywords: list[str]

class GameScores(BaseModel):
    aderencia: int
    coerencia: int
    criatividade: int
    estetica: int
    emocao: int
    total: int

class AgentResponse(BaseModel):
    poema_final: str
    poema_inspiracao: str
    autor_inspiracao: str
    atributos_jogo: GameScores
    comentario_juiz: str
    metricas_tecnicas_extra: dict

# --- Endpoints ---

@app.get("/")
def health_check():
    """Endpoint simples para ver se a API está viva."""
    return {"status": "online", "mode": "Card Game"}

@app.post("/create_card", response_model=AgentResponse)
async def create_card_flow(request: AgentRequest):
    """
    Endpoint principal. Não recarrega o modelo, usa o que está na memória.
    """
    if not request.keywords:
        raise HTTPException(status_code=400, detail="Envie keywords.")

    print(f"🃏 [API] Nova solicitação: {request.keywords}")
    
    try:
        # Estado inicial
        initial_state = {"keywords": request.keywords}
        
        # Invoca o grafo (usa os recursos já carregados na memória)
        final_state = app_workflow.invoke(initial_state)
        
        return AgentResponse(
            poema_final=final_state["generated_poem"],
            poema_inspiracao=final_state["base_poem"],
            autor_inspiracao=final_state["base_author"],
            atributos_jogo=final_state["game_scores"],
            comentario_juiz=final_state["critique_feedback"],
            metricas_tecnicas_extra=final_state["metrics"]
        )
    except Exception as e:
        print(f"Erro interno no workflow: {e}")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    # Roda o servidor. Como é 'main', ele é o processo principal.
    uvicorn.run(app, host="0.0.0.0", port=8000)
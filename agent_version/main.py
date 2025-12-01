from fastapi import FastAPI, HTTPException
from contextlib import asynccontextmanager
from pydantic import BaseModel
import uvicorn
import sys

# Importa os DOIS workflows
from graph_workflow import app_generation, app_evaluation
from tools_mcp import resources

@asynccontextmanager
async def lifespan(app: FastAPI):
    print("\n🚀 INICIALIZANDO API (Dual Endpoints)...")
    try:
        resources.initialize()
    except Exception as e:
        sys.exit(1)
    print("✅ Recursos carregados.\n")
    yield
    print("\n🛑 Encerrando...")

app = FastAPI(lifespan=lifespan)

# --- DTOs (Modelos de Dados) ---

# Request para Geração
class GenerateRequest(BaseModel):
    keywords: list[str]

# Response da Geração (Serve de Input para a Avaliação)
class GenerateResponse(BaseModel):
    keywords: list[str]
    poema_gerado: str
    poema_base: str
    base_author: str

# Request para Avaliação (Recebe tudo o que foi gerado)
class EvaluateRequest(BaseModel):
    keywords: list[str]
    poema_gerado: str
    poema_base: str
    base_author: str

class GameScores(BaseModel):
    aderencia: int
    coerencia: int
    criatividade: int
    estetica: int
    emocao: int
    total: int

class EvaluateResponse(BaseModel):
    atributos_jogo: GameScores
    comentario_juiz: str
    metricas_tecnicas: dict

# --- ENDPOINTS ---

@app.post("/generate_poem", response_model=GenerateResponse)
async def generate_endpoint(request: GenerateRequest):
    """Gera o poema e retorna o contexto (sem avaliar)."""
    print(f"🃏 [GERAÇÃO] Keywords: {request.keywords}")
    
    # Roda apenas o workflow de geração
    final_state = app_generation.invoke({"keywords": request.keywords})
    
    return GenerateResponse(
        keywords=request.keywords,
        poema_gerado=final_state["generated_poem"],
        poema_base=final_state["base_poem"],
        base_author=final_state["base_author"]
    )

@app.post("/evaluate_poem", response_model=EvaluateResponse)
async def evaluate_endpoint(request: EvaluateRequest):
    """Avalia um poema já gerado, recebendo o contexto."""
    print(f"⚖️ [AVALIAÇÃO] Avaliando poema...")
    
    # Monta o estado inicial com tudo o que veio do request
    initial_state = {
        "keywords": request.keywords,
        "generated_poem": request.poema_gerado,
        "base_poem": request.poema_base,
        "base_author": request.base_author
    }
    
    # Roda o workflow de avaliação (apenas o nó crítico)
    final_state = app_evaluation.invoke(initial_state)
    
    return EvaluateResponse(
        atributos_jogo=final_state["game_scores"],
        comentario_juiz=final_state["critique_feedback"],
        metricas_tecnicas=final_state["metrics"]
    )

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
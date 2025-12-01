import json
import random
from graph_workflow import app_workflow # Importa seu workflow atual

# Lista de palavras para gerar variedade
vocabulario = [
    "mar", "saudade", "tempo", "amor", "morte", "vida", "lua", "sol",
    "guerra", "4564yttffghaz", "esperança", "olhos", "vento", "fogo", "pedra",
    "flor", "sonho", "noite", "dia", "caminho", "destino", "alma"
]

def gerar_dataset(qtd_exemplos=50):
    print(f"🔄 Gerando {qtd_exemplos} exemplos para Fine-Tuning...")
    dataset = []

    for i in range(qtd_exemplos):
        # Sorteia 2 ou 3 palavras
        keywords = random.sample(vocabulario, k=random.randint(2, 3))
        
        print(f"[{i+1}/{qtd_exemplos}] Gerando para: {keywords}")
        
        try:
            # Roda seu agente atual
            state = app_workflow.invoke({"keywords": keywords})
            
            # Se a nota for boa (>35 de 50), consideramos um exemplo "Ouro" para treino
            if state["game_scores"]["total"] >= 35:
                entry = {
                    "instruction": f"Escreva um poema curto para um card game usando as palavras: {', '.join(keywords)}.",
                    "input": "",
                    "output": state["generated_poem"]
                }
                dataset.append(entry)
            else:
                print("   -> Descartado (Nota baixa)")
                
        except Exception as e:
            print(f"Erro: {e}")

    # Salva em JSONL (Formato padrão de treino)
    with open("dataset_poemas_ouro.json", "w", encoding="utf-8") as f:
        json.dump(dataset, f, indent=2, ensure_ascii=False)
    
    print(f"✅ Dataset salvo com {len(dataset)} exemplos de alta qualidade.")

if __name__ == "__main__":
    gerar_dataset(20) # Gere uns 50-100 para um teste real
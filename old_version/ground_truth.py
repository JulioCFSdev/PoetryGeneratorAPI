import requests
import json
import time

# --- CONSTANTES DE CONFIGURAÇÃO ---
# URL para o endpoint que gera um poema simples (não o de avaliação)
API_URL = "http://127.0.0.1:8000/generate_poem"
OUTPUT_FILE = "ground_truth_dataset.json"
DELAY_BETWEEN_REQUESTS = 10  # Segundos de espera entre cada requisição

# --- CONJUNTO DE PALAVRAS-CHAVE PARA GERAR O GROUND TRUTH ---
# Adicione ou modifique esta lista para criar um conjunto de dados mais rico e variado.
KEYWORD_SETS = [
    ["mar", "onda", "areia"],
    ["silêncio", "estrela", "ferro"],
    ["cidade", "chuva", "memória"],
    ["amor", "saudade", "distância"],
    ["noite", "lua", "sonho"],
    ["flor", "tempo", "beleza"],
    ["vento", "folha", "outono"],
    ["fogo", "cinzas", "renascer"],
    ["calor", "intenso", "cinzas"],
    ["peste", "agoro", "cura"]
]

def generate_poem(keywords: list) -> str:
    """
    Faz uma requisição para a API para gerar um poema e retorna o texto gerado.
    """
    print(f"Enviando requisição para as palavras-chave: {keywords}...")
    try:
        # Nota: O endpoint /generate_poem espera 3 palavras-chave.
        # Ajuste o endpoint ou as keywords se necessário.
        response = requests.post(API_URL, json={"keywords": keywords}, timeout=60)
        response.raise_for_status()  # Lança um erro para respostas com status 4xx/5xx
        
        data = response.json()
        # A resposta de /generate_poem pode ser diferente. Ajuste a chave se necessário.
        # Supondo que a resposta seja {"poema_gerado": "...", "poema_referencia": "...", ...}
        if "poema_gerado" in data:
            print("Poema recebido com sucesso.")
            return data["poema_gerado"]
        else:
            print(f"AVISO: A resposta da API não continha a chave 'poema_gerado'. Resposta: {data}")
            return None

    except requests.exceptions.RequestException as e:
        print(f"ERRO: Falha ao conectar com a API para as palavras '{keywords}'. Erro: {e}")
        print("Certifique-se de que a API está rodando em http://127.0.0.1:8000.")
        return None

def main():
    """
    Função principal que orquestra a geração do arquivo de ground truth.
    """
    print("--- INICIANDO A GERAÇÃO DO ARQUIVO DE GROUND TRUTH TEMPORÁRIO ---")
    
    ground_truth_data = []

    for keywords in KEYWORD_SETS:
        generated_poem = generate_poem(keywords)

        if generated_poem:
            # Estrutura o dado no formato esperado pelo script de avaliação
            ground_truth_data.append({
                "keywords": keywords,
                "ground_truth_poem": generated_poem
            })
        
        # Aguarda o tempo definido para não sobrecarregar a API
        print(f"Aguardando {DELAY_BETWEEN_REQUESTS} segundos...")
        time.sleep(DELAY_BETWEEN_REQUESTS)

    if not ground_truth_data:
        print("\nNenhum poema foi gerado. O arquivo de ground truth não será criado.")
        return

    # Salva os resultados no arquivo JSON
    try:
        with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
            json.dump(ground_truth_data, f, ensure_ascii=False, indent=2)
        print(f"\n--- SUCESSO! ---")
        print(f"{len(ground_truth_data)} poemas foram gerados e salvos em '{OUTPUT_FILE}'.")
        print("Este arquivo agora pode ser usado como 'ground truth' pelo seu script de avaliação.")
    except IOError as e:
        print(f"\nERRO: Não foi possível salvar o arquivo '{OUTPUT_FILE}'. Erro: {e}")

if __name__ == "__main__":
    main()
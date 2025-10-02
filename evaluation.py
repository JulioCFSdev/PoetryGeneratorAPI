import requests
import json
import numpy as np
from langchain_huggingface import HuggingFaceEmbeddings
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from rouge_score import rouge_scorer
from sklearn.metrics.pairwise import cosine_similarity
import time

# --- CONSTANTES DE CONFIGURAÇÃO ---
API_URL = "http://127.0.0.1:8000/evaluate_poem"
GROUND_TRUTH_FILE = "ground_truth_dataset.json"
EMBEDDING_MODEL_NAME = "neuralmind/bert-base-portuguese-cased"

# --- INICIALIZAÇÃO DO MODELO DE EMBEDDING ---
# Usamos o mesmo modelo da API para consistência na avaliação semântica.
print("Carregando o modelo de embedding para avaliação...")
model_kwargs = {'device': 'cpu'}
embedding_model = HuggingFaceEmbeddings(
    model_name=EMBEDDING_MODEL_NAME,
    model_kwargs=model_kwargs
)
print("Modelo carregado.")

def load_ground_truth_data(filepath: str) -> list:
    """Carrega o conjunto de dados de teste do arquivo JSON."""
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            return json.load(f)
    except FileNotFoundError:
        print(f"Erro: O arquivo '{filepath}' não foi encontrado.")
        return []
    except json.JSONDecodeError:
        print(f"Erro: O arquivo '{filepath}' não é um JSON válido.")
        return []

def get_api_response(keywords: list) -> dict:
    """Faz uma requisição para a API e retorna a resposta gerada."""
    try:
        response = requests.post(API_URL, json={"keywords": keywords}, timeout=60)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        print(f"\nErro ao chamar a API para as palavras '{keywords}': {e}")
        return None

def calculate_semantic_similarity(text1: str, text2: str) -> float:
    """Calcula a similaridade de cosseno entre dois textos usando o modelo de embedding."""
    embeddings = embedding_model.embed_documents([text1, text2])
    similarity_matrix = cosine_similarity([embeddings[0]], [embeddings[1]])
    return similarity_matrix[0][0]

def calculate_bleu_score(reference: str, candidate: str) -> float:
    """Calcula a pontuação BLEU, que mede a precisão."""
    # O token `reference` deve ser uma lista de listas e `candidate` uma lista
    ref_tokens = [reference.split()]
    can_tokens = candidate.split()
    # Usamos SmoothingFunction para evitar score 0 em sentenças curtas
    smoother = SmoothingFunction()
    score = sentence_bleu(ref_tokens, can_tokens, smoothing_function=smoother.method1)
    return score

def calculate_rouge_score(reference: str, candidate: str) -> dict:
    """Calcula as pontuações ROUGE (ROUGE-1, ROUGE-2, ROUGE-L), que medem a revocação."""
    scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
    scores = scorer.score(reference, candidate)
    return {
        'rouge1': scores['rouge1'].fmeasure,
        'rouge2': scores['rouge2'].fmeasure,
        'rougeL': scores['rougeL'].fmeasure,
    }

def main():
    """Função principal que orquestra o processo de avaliação."""
    print("\n--- INICIANDO A AVALIAÇÃO DO PIPELINE RAG ---")
    
    ground_truth_data = load_ground_truth_data(GROUND_TRUTH_FILE)
    if not ground_truth_data:
        print("Nenhum dado de teste encontrado. Encerrando a avaliação.")
        return

    all_metrics = {
        'semantic_similarity': [],
        'bleu': [],
        'rouge1': [],
        'rouge2': [],
        'rougeL': []
    }

    for i, item in enumerate(ground_truth_data):
        print("\n" + "="*80)
        print(f"CASO DE TESTE {i+1}/{len(ground_truth_data)}")
        print(f"Palavras-chave: {item['keywords']}")
        print(f"Ground Truth (Referência): \"{item['ground_truth_poem']}\"")
        print("="*80)

        # 1. Obter a resposta da API
        api_response = get_api_response(item['keywords'])
        
        # Pausa para não sobrecarregar a API
        time.sleep(1)

        if not api_response or 'geracao' not in api_response:
            print("Não foi possível obter uma resposta válida da API. Pulando este caso.")
            continue
            
        generated_poem = api_response['geracao']['poema_gerado']
        print(f"Poema Gerado (Candidato): \"{generated_poem}\"")
        print("-" * 40)

        # 2. Calcular as métricas
        try:
            similarity = calculate_semantic_similarity(item['ground_truth_poem'], generated_poem)
            bleu = calculate_bleu_score(item['ground_truth_poem'], generated_poem)
            rouge = calculate_rouge_score(item['ground_truth_poem'], generated_poem)

            # 3. Armazenar e exibir os resultados
            all_metrics['semantic_similarity'].append(similarity)
            all_metrics['bleu'].append(bleu)
            all_metrics['rouge1'].append(rouge['rouge1'])
            all_metrics['rouge2'].append(rouge['rouge2'])
            all_metrics['rougeL'].append(rouge['rougeL'])
            
            print("Métricas para este caso:")
            print(f"  - Similaridade Semântica: {similarity:.4f} (Quanto mais perto de 1.0, melhor)")
            print(f"  - BLEU Score: {bleu:.4f} (Mede a precisão dos n-grams)")
            print(f"  - ROUGE-L Score: {rouge['rougeL']:.4f} (Mede a sobreposição de conteúdo)")

        except Exception as e:
            print(f"Ocorreu um erro ao calcular as métricas para este caso: {e}")

    # 4. Calcular e exibir o relatório final com as médias
    print("\n\n" + "#"*80)
    print("RELATÓRIO FINAL DE AVALIAÇÃO (MÉDIA DE TODOS OS CASOS)")
    print("#"*80)
    
    if all_metrics['semantic_similarity']:
        avg_similarity = np.mean(all_metrics['semantic_similarity'])
        avg_bleu = np.mean(all_metrics['bleu'])
        avg_rouge1 = np.mean(all_metrics['rouge1'])
        avg_rouge2 = np.mean(all_metrics['rouge2'])
        avg_rougeL = np.mean(all_metrics['rougeL'])

        print(f"Total de casos de teste avaliados: {len(all_metrics['semantic_similarity'])}")
        print(f"\n- Média de Similaridade Semântica: {avg_similarity:.4f}")
        print(f"- Média de BLEU Score: {avg_bleu:.4f}")
        print(f"- Média de ROUGE-1: {avg_rouge1:.4f}")
        print(f"- Média de ROUGE-2: {avg_rouge2:.4f}")
        print(f"- Média de ROUGE-L: {avg_rougeL:.4f}")
    else:
        print("Nenhuma métrica foi coletada. Verifique se a API está rodando e se os dados de teste são válidos.")


if __name__ == "__main__":
    main()

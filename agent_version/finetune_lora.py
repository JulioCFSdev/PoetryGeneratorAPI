"""
Script de Fine-Tuning (LoRA) - Versão Windows/CPU
Corrigido para TRL v0.12+ (SFTConfig)
"""
import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model, TaskType
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
)
from trl import SFTTrainer, SFTConfig # <--- Importação nova

# --- 1. Configurações ---
MODEL_ID = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
OUTPUT_DIR = "./modelo_poeta_finetuned"
DATASET_FILE = "dataset_poemas_cardgame.json"

def main():
    print("🚀 Iniciando Fine-Tuning (Modo CPU/Compatibility)...")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    tokenizer.pad_token = tokenizer.eos_token 

    # --- 2. Carregar Modelo ---
    print("⏳ Carregando modelo na RAM...")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        device_map="cpu",
        torch_dtype=torch.float32
    )

    # --- 3. Configurar LoRA ---
    peft_config = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "v_proj"] 
    )

    model = get_peft_model(model, peft_config)
    print(f"🧠 Parâmetros treináveis: {model.print_trainable_parameters()}")

    # --- 4. Preparar Dataset ---
    try:
        dataset = load_dataset("json", data_files=DATASET_FILE, split="train")
    except Exception as e:
        print(f"❌ Erro ao ler dataset: {e}")
        return

    def format_prompt(sample):
        return f"<|user|>\n{sample['instruction']}\n<|assistant|>\n{sample['output']}"

    # --- 5. Configuração e Treino (CORRIGIDO) ---
    training_args = SFTConfig(
        output_dir=OUTPUT_DIR,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        learning_rate=2e-4,
        logging_steps=1,
        max_steps=5,
        save_strategy="no",
        use_cpu=True,
        fp16=False,
        bf16=False,
        dataset_text_field="text", # Placeholder técnico, usamos formatting_func
        packing=False
    )

    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset,
        args=training_args,
        peft_config=peft_config,
        formatting_func=format_prompt,
    )

    # --- 6. Executar ---
    print("🔥 Treinando... (Aguarde os 5 passos)")
    trainer.train()

    # --- 7. Salvar ---
    print(f"💾 Salvando modelo ajustado em {OUTPUT_DIR}...")
    trainer.model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print("✅ Fine-Tuning concluído com sucesso!")

if __name__ == "__main__":
    main()
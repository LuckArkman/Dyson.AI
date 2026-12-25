import os
import requests
import pandas as pd
import time

# Configurações
DATA_DIR = r"I:\Dyson.AI\Galileu.Node\Dayson\data"
API_URL = "http://localhost:52964/api/Generative/rag-finetune"
EPOCHS = 5

def main():
    # Coletar todos os arquivos parquet do diretório
    parquet_files = [os.path.join(DATA_DIR, f) for f in os.listdir(DATA_DIR) if f.endswith(".parquet")]
    
    if not parquet_files:
        print(f"Nenhum arquivo .parquet encontrado no diretório: {DATA_DIR}")
        return

    print(f"Encontrados {len(parquet_files)} arquivos .parquet. Iniciando o processo de RAG Fine-Tuning...\n")
    
    total_processed = 0

    for file_path in parquet_files:
        print(f"Lendo arquivo: {os.path.basename(file_path)}")
        try:
            # Ler o arquivo parquet
            df = pd.read_parquet(file_path)
            
            # Verificar se existem as colunas 'prompt' e 'response'
            # Pandas normalmente mantém o case, então convertemos os nomes das colunas para minúsculo na verificação
            cols = [c.lower() for c in df.columns]
            
            if 'prompt' not in cols or 'response' not in cols:
                print(f"Ignorando {file_path}: não possui as colunas 'prompt' e 'response'.")
                continue
                
            # Identificar o nome exato da coluna original (case-sensitive)
            prompt_col = df.columns[cols.index('prompt')]
            response_col = df.columns[cols.index('response')]
            
            total_rows = len(df)
            print(f"O arquivo contém {total_rows} pares de prompt/response. Iniciando envio sequencial...")
            
            for index, row in df.iterrows():
                prompt_text = str(row[prompt_col])
                context_text = str(row[response_col])
                
                # Ignorar nulos ou vazios
                if not prompt_text.strip() or not context_text.strip() or prompt_text == 'nan' or context_text == 'nan':
                    continue
                
                payload = {
                    "Prompt": prompt_text,
                    "Context": context_text,
                    "Epochs": EPOCHS
                }
                
                success = False
                retries = 0
                max_retries = 3
                
                # Tentar enviar para a API
                while not success and retries < max_retries:
                    try:
                        response = requests.post(API_URL, json=payload, timeout=600) # Timeout longo (10 minutos) pois o treino pode demorar
                        
                        if response.status_code == 200:
                            total_processed += 1
                            print(f"[Sucesso {total_processed}] Prompt enviado: {prompt_text[:60]}...")
                            success = True
                        else:
                            print(f"[Erro API] Status: {response.status_code}. Resposta: {response.text}")
                            retries += 1
                            time.sleep(2)
                    except requests.exceptions.RequestException as e:
                        print(f"[Exceção de Rede] Erro de conexão: {e}")
                        retries += 1
                        time.sleep(5)
                
                if not success:
                    print(f"[Falha Crítica] O prompt não pôde ser enviado após {max_retries} tentativas. Pulando...")
                    
        except Exception as e:
            print(f"Falha ao ler ou processar o arquivo {file_path}: {e}")

    print(f"\n✅ Processo de treinamento concluído! Total de prompts finalizados: {total_processed}")
    
    print("\n💾 Solicitando persistência do modelo em disco (ONNX)...")
    try:
        save_response = requests.post("http://localhost:52964/api/Generative/save-model", timeout=600)
        if save_response.status_code == 200:
            print("✅ Modelo ONNX salvo com sucesso no servidor!")
        else:
            print(f"⚠️ Erro ao salvar o modelo: Status {save_response.status_code}. Detalhes: {save_response.text}")
    except Exception as e:
        print(f"❌ Falha ao tentar contatar o servidor para salvar o modelo: {e}")

if __name__ == "__main__":
    main()

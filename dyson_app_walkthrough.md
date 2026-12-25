# Walkthrough Exaustivo: O App Cliente Dyson.AI (Edge Multiplataforma)

O aplicativo **Dyson.AI** é a ponta de lança do ecossistema, projetado para rodar primariamente em Smartphones (iOS e Android) e Desktops (Windows e macOS via MacCatalyst). É um software projetado meticulosamente no paradigma *Edge Computing*, operando inferências e bancos de dados integralmente "offline", no metal do dispositivo, garantindo a promessa máxima de privacidade do usuário.

Este documento destrincha criteriosamente a montagem de pacotes, a divisão arquitetônica, a implementação técnica e o ciclo de vida do cliente.

---

## 1. Fundação Técnica e Pacotes NuGet

O arquivo raiz de projeto (`Dyson.AI.csproj`) configura a compilação nativa para `.net9.0`. A engenharia se apoia em bibliotecas cirurgicamente selecionadas para evitar inchaço no binário final.

### 📦 Principais Dependências de Terceiros:
*   **`Microsoft.ML.OnnxRuntime` (v1.26.0):** A alma do aplicativo. Esta biblioteca liga o código C# diretamente às instruções C++ compiladas de CPU/GPU do dispositivo. É o que permite carregar os arquivos pesados dos modelos de linguagem (como o Qwen LLM) para a RAM do smartphone e fazer o processamento neural auto-regressivo de tokens sem travar o aplicativo.
*   **`sqlite-net-pcl` (v1.9.172):** A escolha perfeita para *Edge Persistence*. Um ORM ultraleve que cria e manipula um arquivo de banco de dados (`dyson_chat_history.db3`) silenciosamente dentro do *sandbox* seguro do Android/iOS, mantendo todo o longo histórico de conversas do usuário.
*   **`Nethereum.Web3` & `Nethereum.HdWallet` (v6.1.0):** Implementam a criptografia de Curvas Elípticas (ECDSA) padrão do Ethereum dentro do App. Servem para criar as carteiras hierárquicas locais, armazenar a *Seed Phrase* e assinar (de forma offline) os contratos para pagar processamento P2P utilizando a Dyson Token Coin (DTC).
*   **`Parquet.Net` (v6.0.3):** Uma genialidade de otimização de dados. Usado no RAG para permitir que usuários façam upload de tabelas de Big Data (arquivos `.parquet` de alta compressão) e o aplicativo os leia colunarmente usando o mínimo de memória.
*   **`CommunityToolkit.Maui` (v9.0.1):** Utilizado para prover expansões da interface gráfica, como animações avançadas e Toasts customizados, enriquecendo o *Glassmorphism*.

---

## 2. A Camada Lógica (📁 Services)

A injeção de dependência via Singleton (`MauiProgram.cs`) mantém a RAM gerenciada adequadamente, injetando serviços globais:

### O Orquestrador de Contexto (Model Context Protocol)
*   **`McpService.cs`:** Talvez a engenharia mais crítica do front-end. O LLM rodando na RAM local possui um limite físico (por exemplo, a janela de contexto de 2048 tokens estáticos).
*   *Implementação:* Este script pega o input do usuário, puxa o arquivo histórico completo em SQLite via `ChatHistoryService.cs` e puxa os vetores semânticos através do BERT via `RagService.cs`. O `McpService` intercala esses textos, conta matematicamente a carga de caracteres (limitador ajustado para `MaxSafeContextChars = 7500`), e aplica o corte de "Janela Deslizante" (poda as mensagens mais antigas de forma atômica). Por fim, gera um prompt puro no formato `ChatML` (`<|im_start|>system...`).

### Banco de Dados Vetorial Nativo
*   **`ValesDb.cs`:** É comum que projetos RAG usem o "Pinecone" ou bancos de vetores em nuvem. Para manter o aplicativo 100% offline, os engenheiros recriaram um motor de buscas vetorial do zero no MAUI.
*   *Implementação:* Baseado numa estrutura genérica de listas com trava assíncrona (`ReaderWriterLockSlim`), o `ValesDb` salva matrizes float de 384 dimensões em um binário local. Na hora da consulta, roda laços for em *multithread* para encontrar similaridade através do cálculo de "Produto Escalar" ou "Distância de Cosseno".

### Descentralização e Carteira
*   **`WalletManagerService.cs`:** Carrega de forma encriptada a *Private Key* local com Nethereum. O aplicativo assina os bytes brutais de contratos sem expor chaves à nuvem.
*   **`GossipManagerService.cs` e `OrchestratorAuthClient.cs`:** Lidadores assíncronos. Eles rodam `Task.Run` ocultos de *Polling* e *WebSockets*, pingando o Orquestrador Cloud em intervalos fixos informando: *"Este aplicativo (este Nó) está online na porta 8472 no IP X"*. 

---

## 3. A Interface Multi-Plataforma (📁 Views)

Todo o *Frontend* do app foi escrito usando **XAML** nativo do .NET MAUI com Code-Behind em C#. A arquitetura é desenhada em grades (`Grid`), propiciando renderizações perfeitamente adaptáveis tanto a uma tela *Wide* (Mac) quanto *Narrow* (iPhone).

### Fluxos UI Meticulosos
*   **A Central de Inferência (`ChatPage.xaml` e `ChatPage.xaml.cs`)**
    *   *Funcionamento:* Usa um `CollectionView` ligado a uma lista observável (`ObservableCollection<ChatMessage>`). Ao submeter a pergunta ("OnSendClicked"), uma "Task" assíncrona é disparada, enviando a requisição para o LLM via ONNX.
    *   *Micro-interação:* Enquanto o ONNX processa os tensores, o aplicativo retorna a palavra letra-a-letra num loop assíncrono. O `MainThread.BeginInvokeOnMainThread` atualiza dinamicamente o *label* da mensagem e aciona um *ScrollTo* automático, parecendo que a IA está "digitando".
*   **A Estação de Conhecimento (`RagPage.xaml`)**
    *   *Funcionamento:* A UI usa coletores do sistema de arquivos (`FilePicker`) para escolher arquivos locais de PDFs ou Parquet. O arquivo nunca deixa o celular. O texto dele é injetado localmente no modelo BERT via `RagService`, fatiando-o e alocando-o na memória.
*   **O Histórico e Navegação**
    *   Arquivos como `HistoryPage.xaml` são ativados via gatilho de vida `OnAppearing()`, chamando a rotina SQlite assíncrona (`_chatHistoryService.GetConversationsAsync`). Utiliza injeção via parâmetros de rota para saltar para o `ChatPage` carregando todo o escopo da conversa anterior.

---

## 4. Modelos Brutos e Silício (📁 Models)

Para o aplicativo de smartphone funcionar como uma entidade verdadeiramente autônoma em processamento neural, ele abriga binários massivos na pasta `/Models`.

*   **`model_q4.onnx`:** O Cérebro. Uma rede Causal Neural de ~1.5/2.5 Bilhões de parâmetros quantizada na arquitetura de precisão reduzida (Q4 - INT4) para esmagar os requisitos lógicos da RAM, permitindo a fluidez da linguagem humana sem estourar o telefone.
*   **`bert_embedder.onnx`:** Um modelo menor (Bi-direcional encoder representational from transformers), mas essencial. Seu objetivo é apenas converter textos ingleses ou portugueses para números multidimensionais densos para busca.
*   *Metadados de Tokenização:* Scripts e dicionários como `vocab.json` e `merges.txt` servem para o "Tiktoken". Eles quebram a pergunta escrita em "pedaços/tokens" exatos, garantindo que o ONNX receba Arrays matemáticos formatados com absoluta perfeição.

## Conclusão do Cliente

O App **Dyson.AI** para smartphones rompeu a dependência tecnológica. As ferramentas injetadas (ONNX, ValesDB, Nethereum) garantem que todo o pipeline que comumente usaria milhares de dólares na Amazon Web Services agora execute em milissegundos num Snapdragon ou processador M-Series isolado na palma da mão, protegendo dados bancários e identitários de interceptações da nuvem.

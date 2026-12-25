# Dyson.AI — Monorepo de Inteligência Artificial de Borda, Orquestração P2P e Blockchain Layer-1/L2 (`D.AI-Chain`)

Documentação técnica e arquitetural central do ecossistema **Dyson.AI**, elaborada exclusivamente a partir da inspeção direta do código-fonte, contratos Solidity, configurações Docker/CI, dependências e suítes de testes presentes neste repositório.

---

## Sumário

1. [Visão Geral do Projeto](#1-visão-geral-do-projeto)
2. [Proposta e Diferenciais](#2-proposta-e-diferenciais)
3. [Arquitetura do Sistema](#3-arquitetura-do-sistema)
4. [Implementações Existentes](#4-implementações-existentes)
5. [Funcionalidades e Recursos](#5-funcionalidades-e-recursos)
6. [Inteligência Artificial](#6-inteligência-artificial)
7. [Bibliotecas e Dependências](#7-bibliotecas-e-dependências)
8. [Integrações e Comunicação](#8-integrações-e-comunicação)
9. [Estrutura do Repositório](#9-estrutura-do-repositório)
10. [Fluxos Operacionais](#10-fluxos-operacionais)
11. [Configuração e Instalação](#11-configuração-e-instalação)
12. [Utilização do Sistema](#12-utilização-do-sistema)
13. [Segurança e Confiabilidade](#13-segurança-e-confiabilidade)
14. [Testes e Qualidade](#14-testes-e-qualidade)
15. [Limitações e Estado Atual](#15-limitações-e-estado-atual)
16. [Possibilidades de Evolução](#16-possibilidades-de-evolução)

---

## 1. Visão Geral do Projeto

O **Dyson.AI** é um monorepo multi-linguagem que integra quatro frentes principais de engenharia:

1. **`Dyson.AI` (.NET 9 MAUI):** Aplicativo cliente *Edge AI* para execução local de modelos de linguagem (LLM) e recuperação semântica (RAG) diretamente no dispositivo do usuário, utilizando um motor Transformer proprietário em C# com leitura direta de disco via `mmap` e intrínsecos SIMD (`DyscStorage`).
2. **`Orquestrador` (.NET 8 + MVC + React):** Backend central responsável por autenticação de usuários, gerenciamento de sessões, carteiras sombra em MongoDB, roteamento de nós P2P via WebSockets e grafo de especializações em Neo4j, marketplace simulado de tokens **DTC (Dyson Token Coin)**, cobranças (`payment-requests` / `payment-keys`), reconciliação offline e interfaces web (`dyson_web-main` e `Administration`).
3. **`D.AI-Chain` (`AethosLedger`, .NET 8 + Solidity + Flutter Web + Vue 3):** Camada blockchain proprietária projetada para interoperabilidade JSON-RPC EVM (`chainId: 0xAE7` / `2791`), contratos inteligentes L1/L2 (bridge, escape hatch e ativos offline com taxa protocolar de reconciliação de `0,2%` / `20 bps`), módulo experimental de inferência determinística em ponto fixo (`Proof of Reasoning`) e portal web custodial/watch-only em Flutter Web (`D.AI-Chain/frontend`).
4. **Infraestrutura e Especificações (Raiz e `docs/`):** Orquestração multi-container via `docker-compose.yml`, automação de frontend via `Makefile` e especificações técnicas/comerciais (incluindo o protocolo **DOPP — Dyson Offline Pay Protocol**).

### Problemas que o Sistema Pretende Solucionar
- **Dependência de nuvem e privacidade em IA:** Permitir inferência causal e busca vetorial (RAG) localmente no hardware do usuário sem envio obrigatório de dados sensíveis a APIs centralizadas.
- **Limitação de RAM em dispositivos móveis para LLMs:** Viabilizar execução de modelos de bilhões de parâmetros via mapeamento de arquivo em memória (`MemoryMappedFile` + `madvise`/`mlock`) com o container binário `.dysc` (`NSF!`).
- **Coordenação e incentivo em malha distribuída:** Orquestrar descoberta de nós, especializações semânticas (Neo4j) e liquidação econômica em DTC via camada ledger dedicada (`D.AI-Chain`).
- **Resiliência de pagamentos sem conectividade:** Estabelecer um protocolo criptográfico bilateral (DOPP) de travamento prévio de ativos (`PendingTransfer`), assinatura ECDSA dupla e reconciliação on-chain posterior com taxa determinística de `0,2%`.

---

## 2. Proposta e Diferenciais

| Pilar | Abordagem Técnica Real no Repositório |
| :--- | :--- |
| **Inferência Zero-RAM (`DyscStorage`)** | Motor Transformer completo escrito em C# puro (`DyscInferenceEngine`, `DyscGemm`, `DyscMappedDevice`) operando diretamente sobre ponteiros `mmap` de arquivos `.dysc` com intrínsecos manuais **ARM NEON (`AdvSimd`)** e **x86 AVX2 + FMA (`Avx2`/`Fma`)**, sem depender de runtimes pesados para o LLM principal. |
| **RAG Local Multi-Formato** | Ingestão local de texto manual, **CSV** e **Parquet** (`Parquet.Net`) com vetorização via **MiniLM-L6-v2 (BERT ONNX)** e persistência em banco vetorial embutido (`ValesDb`). |
| **Custódia Separada por Superfície** | O portal web (`D.AI-Chain/frontend`) adota modelo estritamente custodial/watch-only com remoção recursiva de campos de chave privada (`stripPrivateKeys`), enquanto o cliente Edge (`Dyson.AI`) gera carteira HD BIP-39 localmente via `Nethereum.HdWallet`. |
| **Protocolo Offline com Taxa de 0,2% (DOPP)** | Contratos Solidity (`OfflineAsset.sol`) + pipeline de validação criptográfica (`OfflinePayloadSerializer`, `OfflineSignatureValidator`, `AntiFraudEngine`, `OfflineSyncWorker`) com taxa fixa de `20 bps` (`0.002`) e telemetria OpenTelemetry/Prometheus. |
| **Matemática em Ponto Fixo e PoR** | Biblioteca `Aethos.Math.FixedPoint` (`FixedPointInt128`, 44 bits fracionários) acoplada a `ProofOfReasoning` (Keccak-256 determinístico com `CultureInfo.InvariantCulture` e big-endian). |

---

## 3. Arquitetura do Sistema

```mermaid
flowchart TB
    subgraph Clients["Clientes e Interfaces"]
        DW["Orquestrador/dyson_web-main\nReact 19 + Vite 6 (:3001)"]
        DF["D.AI-Chain/frontend\nFlutter Web / Nginx (:8088)"]
        MAUI["Dyson.AI\n.NET 9 MAUI (Edge AI)"]
        ADM["Orquestrador/Administration\nASP.NET Core MVC (AdminLTE)"]
        VUE["Aethos.UI.Dashboard\nVue 3 + SignalR (:3000)"]
    end

    subgraph Orq["Orquestrador (.NET 8 — :5001 / :8080)"]
        ORQ_API["Api + Controllers + Services\nREST + WebSocket /ws + Akka.NET"]
        ORQ_SQLITE[("SQLite\nsessions.db")]
        ORQ_MONGO[("MongoDB\nDyson")]
        ORQ_NEO4J[("Neo4j\nGrafo AiNode-Skill")]
    end

    subgraph Chain["D.AI-Chain / Aethos.Node (.NET 8 — :5097)"]
        RPC["JsonRpcProcessor (POST /)\n+ Controllers REST + SignalR + gRPC"]
        EVM["Aethos.Core.EVM\nOfflineSyncWorker + AntiFraud + Serializer"]
        SC["Aethos.Core.SmartContracts\nAccountRegistry + OfflineAsset.sol"]
        GOV["Aethos.Core.Governance\nGovernanceService + GovernanceVoting"]
        BRIDGE["Aethos.Infrastructure.Bridge\nL1BridgeClient + MerkleProofGenerator"]
        MEM[("Estado em Memória\nRocksDbStore / FakeCollection / OfflineMempoolDb")]
        REDIS[("Redis :6379\nBackplane SignalR / Cache")]
    end

    subgraph L1["Contratos L1 Solidity (Foundry)"]
        SOL_BRIDGE["AethosBridge.sol"]
        SOL_TOKEN["AethosToken.sol"]
        SOL_ESCAPE["EscapeHatch.sol"]
    end

    DW -->|"HTTP REST /api/*"| ORQ_API
    DF -->|"HTTP REST /api/*"| ORQ_API
    DF -->|"REST NFT/AI + JSON-RPC eth_chainId"| RPC
    MAUI -.->|"REST Auth + WS /ws (atualmente isolado no boot)"| ORQ_API
    MAUI -->|"Local: DyscStorage mmap + BERT ONNX + SQLite"| MAUI
    ADM --> ORQ_MONGO
    VUE -.->|"SignalR (endpoint /hubs/admin não mapeado)"| RPC

    ORQ_API --> ORQ_SQLITE
    ORQ_API --> ORQ_MONGO
    ORQ_API --> ORQ_NEO4J
    ORQ_API -->|"HTTP /api/ai-wallet/*"| RPC

    RPC --> EVM
    RPC --> MEM
    EVM --> SC
    EVM --> MEM
    RPC --> REDIS
    BRIDGE --> SOL_BRIDGE
    BRIDGE --> SOL_ESCAPE
```

### Responsabilidades das Camadas
- **`D.AI-Chain/src` (`AethosLedger.sln`):** Camada de ledger L1/L2 composta por 19 projetos `.NET 8`, contratos Foundry (`Aethos.Contracts.L1`), compilador Python (`Aethos.Tools.Compiler`) e dois painéis Vue (`Aethos.UI.Dashboard`, `Aethos.Presentation.Dashboard`).
- **`D.AI-Chain/frontend` (`daichain_web`):** SPA em Flutter Web (Riverpod + GoRouter) para gestão de conta, carteira custodial/watch-only, envio/recebimento, Payment Requests/Keys, Marketplace Spot, NFTs, AI Contracts Lab e monitoramento de rede.
- **`Orquestrador` (`src.sln` + projetos satélites):** Gateway de API, autenticação JWT/SQLite, carteiras sombra em MongoDB, grafo de competências em Neo4j, comunicação WebSocket cifrada com nós, sistema de atores Akka.NET, painel MVC `Administration` e SPA React `dyson_web-main`.
- **`Dyson.AI`:** Aplicativo multiplataforma `.NET 9 MAUI` focado em execução local de LLMs (`DyscStorage`), RAG (`RagService` + `ValesDb`), histórico em SQLite (`ChatHistoryService`) e carteira BIP-39 (`WalletManagerService`).

---

## 4. Implementações Existentes

### 4.1 `D.AI-Chain` (Backend / Ledger)
- **Value Objects e Domínio (`Aethos.Domain`):** `ContractAddress` (regex estrito `^[0-9a-fA-F]{40}$`), `BlockHash` e `ResultHash` (`^[0-9a-fA-F]{64}$`), `GuardianThreshold`, `OfflinePayerPayload` (incluindo `Amount`), `OfflineReceiverPayload`, `BlockEntity`, `TransactionEntity`.
- **Pipeline Offline (`Aethos.Core.EVM` + `Aethos.Core.SmartContracts` + `Aethos.Core.Persistence`):**
  - `OfflinePayloadSerializer`: serialização canônica JSON UTF-8 e `ComputePayloadHash` em SHA-256 vinculando `timestamp`, `txNonce`, `senderAddress`, `receiverAddress`, `serialNumbers`, `assetHashes` e `amount`.
  - `OfflineSignatureValidator`: verificação ECDSA real via `Nethereum.Signer.EthereumMessageSigner.EncodeUTF8AndEcRecover`.
  - `AntiFraudEngine`: exige lista não-vazia de `SerialNumbers`, existência do ativo, correspondência de proprietário e estado estrito `AssetState.PendingTransfer`.
  - `AccountRegistry`: registro thread-safe (`lock`) de tipos de conta (`EOA`, `SmartWallet`, `AiWallet`) e ativos offline (`Free`, `PendingTransfer`, `Confirmed`, `Canceled`, `Expired`).
  - `OfflineSyncWorker`: `BackgroundService` (ciclo de 5s) que limpa locks expirados, pareia payloads da `OfflineMempoolDb`, valida assinaturas e anti-fraude, calcula taxa de `0,2%` (`ReconciliationFeeRate = 0.002m`), executa `settleOfflineTransfer` via `EvmTransactionProcessor` e registra métricas em `OfflineTelemetry` (`Meter("Aethos.Offline.Mempool")`, exportado no OpenTelemetry Prometheus `/metrics`).
- **Superfície RPC / REST / SignalR / gRPC (`Aethos.Presentation.RPC` + `Aethos.Node`):**
  - `JsonRpcProcessor` (`POST /`): responde JSON-RPC 2.0 (`web3_clientVersion`, `eth_chainId` → `"0xAE7"`, `eth_blockNumber`, `eth_getBalance`, `eth_estimateGas`, `eth_getTransactionCount`, `eth_sendRawTransaction`, `eth_getTransactionReceipt`, `aethos_getPoR`, `aethos_getActivationTrace`, `aethos_submitOfflineTransaction`).
  - `AiWalletController` (`/api/ai-wallet`): criação/registro sem retorno de chave privada, consulta de saldo e transferência com mensagem canônica vinculada (`daichain:transfer:v1|from|to|amount|nonce`), `ecrecover`, proteção contra replay por nonce, validação de `Amount > 0` e verificação de saldo suficiente com lock atômico.
  - `AssetController`, `NftController`, `AiContractController`, `MainnetController`, `TestnetController`: operações em memória (`MongoDbService` / `FakeCollection<T>`).
  - `ConsensusService` (gRPC), `NetworkHealthHub` (`/hubs/health`), `TransactionFeedHub` (`/hubs/transactions`), `WebSocketSubscriptionManager` (`/ws`), `/health` e `/metrics`.
- **Governança (`Aethos.Core.Governance`):** `GovernanceService` (pausa global de inferência), `GovernanceVoting` (votação ponderada por stake com bloqueio de voto duplo e rejeição de stake `<= 0`) e `ShadowModeManager`.
- **Bridge L1 (`Aethos.Infrastructure.Bridge` + `Aethos.Contracts.L1`):**
  - `L1BridgeClient`: chamada `commitState(uint256,bytes32,bytes32)` alinhada a `AethosBridge.sol`.
  - `MerkleProofGenerator`: folhas `keccak256(abi.encodePacked(address, uint256))` e árvore sorted-pair compatíveis byte-a-byte com `EscapeHatch.sol` (incluindo `ComputeRoot` e `VerifySolidityProof`).
  - Contratos Solidity: `AethosBridge.sol`, `AethosToken.sol` (ERC20 Burnable + Ownable, 1B `$AETH`), `EscapeHatch.sol` (com transferência efetiva `IERC20.transfer`) e `OfflineAsset.sol` (`onlyContractOwner` em `mintAsset`, `RECONCILIATION_FEE_BPS = 20`, `ecrecover` bilateral e retorno ao estado `Free` após liquidação).

### 4.2 `Orquestrador`
- **Autenticação e Sessão (`SessionController`, `AuthService`, `TokenService`, `SessionService`, `SqliteUserRepository`):**
  - Registro (`POST /api/session/register`) com criação/registro de carteira na `D.AI-Chain` (ou endereço EVM fallback criptográfico de 42 chars) e hash de senha em **PBKDF2** (`IPasswordHasher<User>`, com verificação retrocompatível em tempo constante para hashes legados SHA-256).
  - Login (`POST /api/session/login`) emitindo JWT (`ClaimTypes.NameIdentifier = user.Id`, `wallet_address = user.WalletAddress`) persistido na tabela `user_sessions` em SQLite.
  - Perfil (`GET` / `PUT /api/session/me`) autenticado via `[Authorize]`.
- **Carteiras, Tokens e Marketplace (`WalletController`, `TokenController`, `MarketplaceController`, `WalletService`, `OfflineWalletService`):**
  - Saldo, histórico, smart contracts, AI contracts e transferências sincronizadas com MongoDB + `DAIChainServiceClient`, com `[Authorize]` e checagem de titularidade da carteira.
  - `OfflineWalletService` (`POST /api/wallet/offline-sync` e `/offline-lock`, `[Authorize]`): staging em memória com cálculo e retorno da taxa de `0,2%` (`reconciliationFee` e `netAmount`).
  - `MarketplaceController`: preço/candles thread-safe (agrupados por `Year/Month/Day/Hour/Minute`), histórico de trades e ordens `buy`/`sell` protegidas por `[Authorize]`.
- **Cobranças e Chaves (`PaymentRequestsController`, `PaymentKeysController`):** CRUD em memória de Payment Requests e Payment Keys one-time com proteção anti-IDOR (validação de `wallet_address` / role `Admin`).
- **Rede P2P, WebSockets e Grafo (`NodeController`, `ChatController`, `NodeClient`, `ChatService`, `GraphDbService`, `GossipService`, `AkkaHostedService`):**
  - Handshake WebSocket em `/ws` via `X-User-Auth` (sessão SQLite) ou `X-Node-Auth` (JWT de nó), comunicação cifrada em AES-CBC via `NodeClient`.
  - Consultas Cypher parametrizadas no Neo4j (`(AiNode)-[:SPECIALIZES_IN]->(Skill)`) servindo `/api/node/graph-data` e `/api/node/health`.
- **Painéis Web no Orquestrador:**
  - `Orquestrador/dyson_web-main`: SPA React 19 + Vite 6 + Tailwind v4 + D3 + Motion integrada ao Orquestrador (Auth, Chat, Marketplace com gráfico OHLC SVG, Saúde da Rede, Grafo D3 em Canvas, Perfil, Carteira, Smart/AI Contracts).
  - `Orquestrador/Administration`: Painel ASP.NET Core MVC (AdminLTE 3.2) autenticado por Cookie + BCrypt sobre MongoDB para gestão de administradores, produtos/planos e pedidos.

### 4.3 `Dyson.AI` (.NET 9 MAUI — Edge AI)
- **Motor `DyscStorage` (41 arquivos C#, ~11.551 linhas):**
  - Container binário `NSF!` v2 (`SuperBlock` 4 KB, `BlockBitmap` 32 MB, `TensorIndex` 65.536 slots, `BlockIdsPool` 4 MB, `DataBlocks` expansíveis).
  - `DyscMappedDevice`: `MemoryMappedFile` + P/Invoke `libc` (`madvise`, `mlock`, `mincore`, `msync`, `posix_fadvise`), zeragem criptográfica de buffers temporários (`CryptographicOperations.ZeroMemory`).
  - `DyscGemm` + `DyscInferenceEngine`: inferência causal real para **Qwen2-GQA-dense** (e suporte a Qwen3-MoE/SSM) com GEMM SIMD em ARM NEON e x86 AVX2+FMA.
- **Serviços Locais:** `LlmService` (streaming token-a-token com `ResetKvCache()` por turno), `VocabularyManager` + `QwenByteLevel` (tokenização BPE sobre `GalileoNode.db`), `RagService` (MiniLM-L6-v2 ONNX + leitura CSV/Parquet), `ValesDb` (armazenamento vetorial JSON), `ChatHistoryService` (SQLite `sqlite-net-pcl` ordenado por `DateTime`), `McpService` (janela deslizante ChatML de 7.500 chars), `WalletManagerService` (HDWallet BIP-39 em `SecureStorage`), `OrchestratorAuthClient`, `OrchestratorWebSocketClient`, `GossipManagerService` (NodeId determinístico SHA-256).

### 4.4 `D.AI-Chain/frontend` (Flutter Web — `daichain_web`)
- **Arquitetura:** 120 arquivos `.dart` em `lib/`, 87 arquivos em `test/`, Riverpod 2 + GoRouter com `ShellRoute`, code splitting (`DeferredRouteLoader`), l10n (`pt`/`en`), Nginx com cabeçalhos OWASP/CSP e pipeline CI completo.
- **Módulos:** Auth (`/Session/*`), Dashboard modular, Carteira custodial e watch-only, Envio com `Idempotency-Key`, Recebimento/QR, Payment Requests/Keys, Histórico, Marketplace Spot, Rede P2P, Galeria de NFTs e AI Contracts Lab (`ChainApi` em `:5097`), bloqueio explícito via `FeatureUnavailablePage` para MFA, recovery e DEX swap.

---

## 5. Funcionalidades e Recursos

| Área Funcional | Componentes Envolvidos | Estado Real |
| :--- | :--- | :--- |
| **Autenticação & Perfil (JWT)** | `Orquestrador` (`SessionController`, `AuthService`, `TokenService`), `dyson_web-main`, `D.AI-Chain/frontend` | **Implementado** (PBKDF2 + SQLite sessions + JWT) |
| **Inferência LLM Local Zero-RAM** | `Dyson.AI` (`LlmService`, `DyscStorage`, `VocabularyManager`, `ChatPage`) | **Implementado** (Qwen2-1.5B em `Dayson.dysc`) |
| **RAG Offline (Manual / CSV / Parquet)** | `Dyson.AI` (`RagService`, `ValesDb`, `RagPage`) | **Implementado** (BERT ONNX em desktop; fallback vetorial no Android se asset ausente; epochs simuladas) |
| **Histórico de Conversas Local** | `Dyson.AI` (`ChatHistoryService`, `HistoryPage`) | **Implementado** (SQLite local) |
| **Carteira & Transferências DTC** | `Orquestrador` (`WalletController`, `WalletService`), `D.AI-Chain` (`AiWalletController`), `D.AI-Chain/frontend`, `dyson_web-main` | **Implementado** (ECDSA + nonce + saldo em `D.AI-Chain`; saldo sombra em MongoDB no Orquestrador) |
| **Payment Requests & Payment Keys** | `Orquestrador` (`PaymentRequestsController`, `PaymentKeysController`), `D.AI-Chain/frontend` | **Implementado** (armazenamento em RAM no Orquestrador, com proteção anti-IDOR) |
| **Pagamentos Offline (DOPP) + Taxa 0,2%** | `D.AI-Chain` (`OfflineAsset.sol`, `OfflineSyncWorker`, `AntiFraudEngine`, `OfflinePayloadSerializer`), `Orquestrador` (`OfflineWalletService`) | **Parcial** (núcleo criptográfico, anti-fraude, cálculo de 0,2% e telemetria implementados; sem transporte físico BLE/NFC no app MAUI e sem encaminhamento automático Orquestrador → D.AI-Chain) |
| **Marketplace DTC (Spot)** | `Orquestrador` (`MarketplaceController`), `dyson_web-main`, `D.AI-Chain/frontend` | **Parcial** (ordens autenticadas e candles funcionais; motor de preços sintético em memória) |
| **Topologia & Saúde da Rede P2P** | `Orquestrador` (`NodeController`, `GraphDbService` / Neo4j), `dyson_web-main` (`NetworkGraph`), `D.AI-Chain/frontend` | **Implementado** (grafo Neo4j real; parte das métricas de saúde estáticas) |
| **NFTs & AI Contracts Lab** | `D.AI-Chain` (`NftController`, `AiContractController`), `D.AI-Chain/frontend` (`ChainApi`) | **Parcial / Mock** (NFTs em RAM; execução de AI Contract simulada) |
| **Bridge L1 & Escape Hatch** | `Aethos.Contracts.L1` (`AethosBridge.sol`, `EscapeHatch.sol`), `Aethos.Infrastructure.Bridge` | **Parcial** (ABI e Merkle proof alinhados; `StateRootPublisher` desabilitado e stub) |
| **Administração de Planos/Pedidos** | `Orquestrador/Administration` (MVC AdminLTE + MongoDB) | **Implementado** (CRUD e relatórios com auth por Cookie) |

---

## 6. Inteligência Artificial

### 6.1 Motor Causal Local (`Dyson.AI/DyscStorage` + `LlmService`)
- **Modelo efetivamente executado:** `Coder-0.5B-Instruct/settings.ai` especifica um Transformer **Qwen2** com **28 camadas, `hidden_size=1536`, 12 attention heads, 2 KV heads (GQA), `head_dim=128`, `intermediate_size=8960` e `vocab_size=151936`** (arquitetura Qwen2.5-1.5B) armazenado no container binário `Dayson.dysc` (4,2 GB, excluído do Git via `.gitignore`).
- **Pipeline de inferência:** Tokenização ChatML + BPE guloso (`VocabularyManager` + `QwenByteLevel` sobre `Models/GalileoNode.db`) → `DyscInferenceEngine.ResetKvCache()` → loop autoregressivo (`maxTokens = 512`, greedy decoding, parada em `<|im_end|>` / `<|endoftext|>` / IDs `151643`/`151645`) com `DyscGemm` SIMD (NEON/AVX2+FMA) direto sobre páginas `mmap`.
- **Componentes experimentais em `DyscStorage`:** `DyscTrainingEngine`, `DyscGradientStore` (Adam SIMD in-place com COW + WAL), `DyscLossEngine` (Cross-Entropy), `DyscDiskKvCache`, além de stubs conceituais (`DyscKernel`, `DyscForwardDispatcher`, `DyscAutogradEngine`, `DyscActivationCache`, `DyscSystemSector`) espelhando os documentos `Dyson.AI/Kernel/Part_01..20.md`.

### 6.2 RAG e Memória Semântica (`RagService`, `ValesDb`, `McpService`)
- **Embeddings:** `Models/Bert/model.onnx` (`all-MiniLM-L6-v2`, 384 dimensões) executado via `Microsoft.ML.OnnxRuntime` com WordPiece tokenizer, mean pooling e normalização L2. Em ambientes sem o arquivo ONNX no diretório base, utiliza fallback determinístico por senoide.
- **Armazenamento Vetorial:** `ValesDb` (`vales_vector_store.db` em JSON com `ReaderWriterLockSlim` e busca por similaridade de Cosseno, Euclidiana, Manhattan e Produto Escalar).
- **Orquestração de Contexto:** `McpService` (registrado no DI em `MauiProgram.cs`) combina busca top-2 do RAG com histórico SQLite aplicando janela deslizante de `MaxSafeContextChars = 7500` em formato ChatML.
- **Memória Vetorial no Orquestrador:** `Orquestrador/MemorySystem/VectorMemoryService.cs` implementa CRUD/busca vetorial em **Qdrant** (1536d, Cosine), atualmente desconectado da API principal.

### 6.3 LSTM Determinística & Proof of Reasoning (`D.AI-Chain`)
- **`Aethos.Core.AI.LSTM`:** Rede LSTM de 4 camadas operando sobre `FixedPointInt128` (`Aethos.Math.FixedPoint`) e `ActivationLUT`, gerando `ProofOfReasoning` (Keccak-256 determinístico sobre softmax e trilha de ativações).
- **Limitações atuais:** O projeto `Aethos.Core.AI.LSTM` não é referenciado diretamente por `Aethos.Node`; `LstmNetwork.ImportFromOnnx` ainda é stub (inicializa pesos zerados); `Aethos.Tools.Compiler` (`quantizer.py`/`exporter.py`) quantiza matrizes aleatórias para Q20.44 sem leitor ONNX real.

### 6.4 Provedores LLM Externos & Datasets (`Orquestrador`)
- `OpenAIProvider`, `AnthropicProvider` e `GoogleGeminiProvider` estão implementados sob `IAIProvider`, mas não estão registrados no container de DI do `Orquestrador/Api/Program.cs`.
- `Orquestrador/Dayson/` concentra datasets de experimentos ML/NLP (corpus em português `pt_0.txt`–`pt_10.txt`, `sft_synthetic_dataset.txt`, `dyson_boost.jsonl`, `rag_dataset_20.json`, `vocab.db` e metadados de tensores).

---

## 7. Bibliotecas e Dependências

### 7.1 `D.AI-Chain` (.NET 8 — gerenciamento central via `Directory.Packages.props`)
- **Web3 / Criptografia:** `Nethereum.Web3`, `Nethereum.Signer`, `Nethereum.Contracts`, `Nethereum.Util`, `Nethereum.RLP` (`6.1.0`), `HashLib4CSharp` (`1.5.0`).
- **Infraestrutura / Comunicação:** `Grpc.AspNetCore` (`2.76.0`), `Google.Protobuf` (`3.34.1`), `Microsoft.AspNetCore.SignalR.StackExchangeRedis` (`8.0.0`), `StackExchange.Redis` (`2.12.14`), `StreamJsonRpc` (`2.24.84`), `Microsoft.AspNetCore.Authentication.JwtBearer` (`8.0.0`).
- **Arquitetura / Resiliência / Observabilidade:** `MediatR` (`14.1.0`), `FluentValidation` (`12.1.1`), `Polly` (`8.6.6`), `OpenTelemetry.Exporter.Prometheus.AspNetCore`, `OpenTelemetry.Instrumentation.AspNetCore`, `OpenTelemetry.Instrumentation.Runtime`.
- **IA / Testes:** `Microsoft.ML.OnnxRuntime` (`1.24.4`), `xunit` (`2.9.2`), `Moq` (`4.20.72`), `FluentAssertions` (`7.0.0`), `Testcontainers.Redis` (`3.10.0`).
- **Solidity:** Foundry (`solc = 0.8.24` em `Aethos.Contracts.L1`, `^0.8.19` em `OfflineAsset.sol`).

### 7.2 `Orquestrador` (.NET 8)
- **Persistência:** `MongoDB.Driver` (`3.6.0`), `Microsoft.Data.Sqlite`, `Neo4j.Driver` (`6.1.2`), `Qdrant.Client` (em `MemorySystem`).
- **Concorrência & Atores:** `Akka`, `Akka.Remote`.
- **Segurança & Web:** `Microsoft.AspNetCore.Authentication.JwtBearer`, `Microsoft.AspNetCore.Identity` (`PasswordHasher<User>`), `BCrypt.Net-Next` (em `Administration`), `Swashbuckle.AspNetCore`.
- **Workflows & Testes:** `Jint` (engine JS em `WorkflowEngine`), `xunit` (`2.9.2`), `Moq` (`4.20.72`) em `Orquestrador.Tests`.

### 7.3 `Dyson.AI` (.NET 9 MAUI)
- `Microsoft.Maui.Controls`, `CommunityToolkit.Maui` (`9.0.1`), `Microsoft.ML.OnnxRuntime` (`1.26.0`), `Microsoft.Data.Sqlite` (`8.0.8`), `sqlite-net-pcl` (`1.9.172`), `Nethereum.HdWallet` / `Nethereum.Web3` (`6.1.0`), `Parquet.Net` (`6.0.3`), `Newtonsoft.Json` (`13.0.3`).

### 7.4 Frontends Web
- **`D.AI-Chain/frontend` (Flutter Web):** `flutter_riverpod` (`^2.6.1`), `go_router` (`^14.8.1`), `http`, `google_fonts`, `intl`, `equatable`, `qr_flutter`, `flutter_localizations`.
- **`Orquestrador/dyson_web-main` (React/Vite):** `react` (`^19.0.1`), `react-dom`, `typescript` (`~5.8.2`), `vite` (`^6.2.3`), `tailwindcss` (`^4.1.14`), `lucide-react`, `motion`, `d3` (`^7.9.0`), `clsx`, `tailwind-merge`. *(Nota: `@google/genai`, `express`, `recharts`, `dotenv` e `tsx` constam no `package.json`, mas não são importados em `src/`.)*
- **`Aethos.UI.Dashboard` / `Aethos.Presentation.Dashboard`:** Vue 3, Vite, TypeScript, `@microsoft/signalr`, `d3`, `viem` / `ethers`, `pinia`.

---

## 8. Integrações e Comunicação

| Origem → Destino | Protocolo / Porta | Endpoints / Mecanismos Principais |
| :--- | :--- | :--- |
| **`dyson_web-main` → `Orquestrador`** | HTTP REST (`:5001/api`, via `VITE_API_URL`) | `/session/{login,register,me}`, `/chat`, `/wallet/*`, `/marketplace/*`, `/node/{status,health,graph-data}` |
| **`D.AI-Chain/frontend` → `Orquestrador`** | HTTP REST (`:5001/api`, via `--dart-define=ORCHESTRATOR_URL`) | `/Session/*`, `/Wallet/*`, `/payment-requests/*`, `/payment-keys/*`, `/Marketplace/*`, `/node/*` |
| **`D.AI-Chain/frontend` → `D.AI-Chain`** | HTTP REST + JSON-RPC 2.0 (`:5097`) | `POST /` (`eth_chainId`), `GET /api/nft/wallet/{addr}`, `GET /api/ai-contract/{addr}/debug`, `POST /api/ai-contract/execute` |
| **`Orquestrador` → `D.AI-Chain`** | HTTP REST (`BlockchainSettings:DAIChainBaseUrl`, padrão `:5097`) | `POST /api/ai-wallet/{create,register,transfer}` |
| **`Orquestrador` ↔ Bancos** | SQLite local / MongoDB `:27017` / Neo4j Bolt `:7687` | Sessões/Usuários (SQLite), Carteiras/Transações/Contratos/Admin (MongoDB), Grafo de Skills (Neo4j) |
| **`Dyson.AI` ↔ `Orquestrador`** | HTTP REST + WebSocket (`ws://.../ws`) | `/api/Session/{login,register}` + frames binários AES-CBC (`X-User-Auth` / `X-Node-Auth`) |
| **`Aethos.Node` ↔ Validadores / Dashboards** | gRPC / SignalR / WebSocket / Prometheus | `ConsensusP2P` (gRPC), `/hubs/health`, `/hubs/transactions` (backplane Redis `:6379`), `/ws`, `/metrics`, `/health` |

---

## 9. Estrutura do Repositório

```text
Dyson.AI/
├── README.md                                  # Esta documentação técnica central
├── .gitignore                                 # Exclusão de builds, segredos e pesos binários (>100 MB)
├── .env.example                               # Modelo de variáveis de ambiente (MongoDB / Neo4j)
├── docker-compose.yml                         # Composição global da stack (inclui D.AI-Chain/src/docker-compose.yml)
├── Makefile                                   # Atalhos para build/test/smoke do D.AI-Chain/frontend
├── CodeAnalyzer.py                            # Script utilitário legado de varredura de código
├── docs/
│   └── RELATORIO_TECNICO_TAXA_GAS_RECONCILIACAO_OFFLINE.md
├── *.md                                       # Whitepaper, walkthroughs e especificação comercial/técnica DOPP
│
├── D.AI-Chain/                                # Blockchain Layer-1/L2 (AethosLedger) + Portal Web Flutter
│   ├── docs/                                  # ADRs, especificações de integração, CHAIN_IDS, sprints_frontend/
│   ├── frontend/                              # SPA Flutter Web (daichain_web, 120 arquivos lib/, 87 testes, Nginx)
│   └── src/
│       ├── AethosLedger.sln                   # Solução .NET 8 (19 projetos)
│       ├── Directory.Packages.props           # Central Package Management
│       ├── docker-compose.yml                 # Sequencer, Validator, Dashboard Vue e Frontend Flutter
│       ├── docker-compose.infra.yml           # Redis, Seq, Prometheus, Grafana, OTel Collector
│       ├── Aethos.Domain/                     # Entidades, Value Objects e interfaces de domínio
│       ├── Aethos.Math.FixedPoint/            # FixedPointInt128, LUTs, Matrix/Vector
│       ├── Aethos.Core.AI.LSTM/               # LSTM 4 camadas e ProofOfReasoning determinístico
│       ├── Aethos.Core.Consensus/             # gRPC ConsensusService, Sequencer, DivergenceGuard, Slashing
│       ├── Aethos.Core.EVM/                   # EvmTransactionProcessor, OfflineSyncWorker, AntiFraud, Serializer
│       ├── Aethos.Core.Governance/            # GovernanceService, GovernanceVoting, ShadowModeManager
│       ├── Aethos.Core.Persistence/           # RocksDbStore (in-memory), OfflineMempoolDb
│       ├── Aethos.Core.SmartContracts/        # AccountRegistry, ERC-4337 e Contracts/OfflineAsset.sol
│       ├── Aethos.Core.Network.RPC/           # Projeto vazio (superfície RPC reside em Aethos.Presentation.RPC)
│       ├── Aethos.Application/                # MediatR Commands, FluentValidation, Behaviors (Guard/Validation/Retry)
│       ├── Aethos.Infrastructure.Bridge/      # L1BridgeClient, MerkleProofGenerator, StateRootPublisher
│       ├── Aethos.Infrastructure.Cache/       # InferenceCache (Redis)
│       ├── Aethos.Presentation.RPC/           # JsonRpcProcessor, Controllers REST, Hubs SignalR, WebSockets
│       ├── Aethos.Presentation.Admin/         # Template ASP.NET Core (WeatherForecast)
│       ├── Aethos.SDK/                        # AethosClient, AethosContractCompiler
│       ├── Aethos.Node/                       # Daemon principal (Program.cs, DependencyInjection.cs, Dockerfile)
│       ├── Aethos.Contracts.L1/               # Foundry: AethosBridge.sol, AethosToken.sol, EscapeHatch.sol
│       ├── Aethos.Tools.Compiler/             # Scripts Python de quantização Q20.44
│       ├── Aethos.UI.Dashboard/               # SPA Vue 3 + Vite + SignalR + D3
│       ├── Aethos.Presentation.Dashboard/     # Segunda SPA Vue 3 (template)
│       └── Aethos.Tests.{Unit,Integration,Performance}/
│
├── Orquestrador/                              # Backend central .NET 8 + Painéis Web + Protótipos
│   ├── src.sln                                # Solução principal .NET 8 (10 projetos)
│   ├── Api/                                   # Entrypoint ASP.NET Core, /ws, Dockerfile, appsettings.json
│   ├── Controllers/                           # 8 Controllers REST (Session, Wallet, Token, Marketplace, Node, Chat, Payments)
│   ├── Services/                              # Auth, Token, Session, Wallet, OfflineWallet, GraphDb, Akka, Gossip, AIProviders
│   ├── Data/                                  # MongoDataController, MongoDbSettings
│   ├── Repositories/                          # Repositorio<T> (MongoDB), SqliteUserRepository, PaymentRepository
│   ├── Dtos/ & Records/ & Enums/ & Interfaces/# Modelos de domínio, DTOs, records polimórficos P2P e contratos
│   ├── Middlewares/                           # ErrorHandlingMiddleware (JSON estruturado)
│   ├── Orquestrador.Tests/                    # Suíte xUnit de segurança, auth, sessão, IDOR e runtime
│   ├── Administration/                        # Painel ASP.NET Core MVC (AdminLTE + MongoDB)
│   ├── MemorySystem/                          # VectorMemoryService (Qdrant — fora de src.sln)
│   ├── dyson_web-main/                        # SPA React 19 + Vite 6 + Tailwind v4 + D3 + Dockerfile
│   ├── Dayson/                                # Corpus PT-BR, vocabulário SQLite e datasets RAG/SFT
│   ├── UIUX/                                  # Protótipo visual Figma Make (React/Tailwind, sem backend)
│   └── WinApp/                                # Protótipo desktop .NET MAUI Windows (sem backend)
│
└── Dyson.AI/                                  # App .NET 9 MAUI (Edge AI Multiplataforma)
    ├── Dyson.AI.csproj                        # Projeto MAUI (net9.0-android / ios / maccatalyst / windows)
    ├── MauiProgram.cs                         # DI Singletons (ValesDb, Rag, Llm, ChatHistory, Mcp, Auth, WS, Gossip, Wallet)
    ├── DyscStorage/                           # Motor Transformer Zero-RAM mmap + SIMD NEON/AVX2 (41 arquivos C#)
    ├── Services/                              # LlmService, RagService, ValesDb, McpService, ChatHistory, Wallet, WS, Gossip
    ├── Views/                                 # Páginas XAML (Welcome, Main, Login, Register, Chat, History, Rag, Bank, NodeSettings)
    ├── Models/                                # Vocabulário SQLite (GalileoNode.db), configs tokenizer e modelos locais
    ├── Kernel/                                # Documentação conceitual do Kernel DYSC (Part_01..Part_20.md)
    └── Platforms/                             # Manifests e configurações nativas (Android, iOS, MacCatalyst, Windows)
```

---

## 10. Fluxos Operacionais

### 10.1 Fluxo de Autenticação, Sessão e Transferência DTC

```mermaid
sequenceDiagram
    participant Client as Web / Cliente
    participant Orq as Orquestrador (:5001)
    participant SQLite as SQLite (sessions.db)
    participant Mongo as MongoDB (Dyson)
    participant Chain as D.AI-Chain (:5097)

    Client->>Orq: POST /api/session/register {name, email, password}
    Orq->>Chain: POST /api/ai-wallet/create
    Chain-->>Orq: {address: "0x..."} (sem privateKey)
    Orq->>Mongo: RegisterWalletAsync(address)
    Orq->>SQLite: InsertOneAsync(User com hash PBKDF2)
    Orq-->>Client: 200 OK {success: true, walletAddress}

    Client->>Orq: POST /api/session/login {email, password}
    Orq->>SQLite: Verifica hash PBKDF2 + grava user_sessions
    Orq-->>Client: 200 OK {token (JWT), walletAddress, email}

    Client->>Orq: POST /api/wallet/transfer (Authorization: Bearer JWT)
    Orq->>Orq: Valida titularidade (wallet_address == FromAddress)
    Orq->>Chain: POST /api/ai-wallet/transfer (ECDSA + Nonce + Mensagem Canônica)
    Chain-->>Orq: 200 OK {transactionHash}
    Orq->>Mongo: Atualiza saldo sombra e registra TransactionDocument
    Orq-->>Client: 200 OK {Success: true}
```

### 10.2 Fluxo de Inferência Local + RAG no `Dyson.AI` (MAUI)
1. O usuário envia um prompt em `ChatPage.xaml`.
2. `ChatHistoryService` persiste a mensagem do usuário em `dyson_chat_history.db3` (SQLite).
3. `RagService` vetoriza a consulta (MiniLM-L6-v2 ONNX) e busca blocos similares no `ValesDb`.
4. `LlmService.RunDyscCausalLoopAsync` chama `_dyscEngine.ResetKvCache()`, tokeniza o prompt via `VocabularyManager` + `QwenByteLevel` (`GalileoNode.db`) e executa o loop autoregressivo no `DyscInferenceEngine` (pesos `mmap` + `DyscGemm` SIMD).
5. Os tokens são entregues em *streaming* assíncrono (`IAsyncEnumerable<string>`) na UI e a resposta completa é salva no `ChatHistoryService`.

### 10.3 Fluxo de Reconciliação Offline (DOPP — Taxa 0,2%)
1. Um ativo entra em `AssetState.PendingTransfer` com `LockTimeoutBlock` definido (`OfflineAsset.sol` / `AccountRegistry`).
2. `OfflinePayerPayload` (incluindo `Amount`) gera `PayloadHash` via `OfflinePayloadSerializer.ComputePayloadHash` e é assinado com ECDSA pelo pagador; o recebedor assina o mesmo `PayloadHash` em `OfflineReceiverPayload`.
3. Ao reconectar, o payload é submetido ao Orquestrador (`POST /api/wallet/offline-sync`, `[Authorize]`), que calcula e informa a taxa de `0,2%` (`reconciliationFee = amount * 0.002`, `netAmount = amount * 0.998`).
4. Na `D.AI-Chain`, o `OfflineSyncWorker` pareia `Payer` e `Receiver` na `OfflineMempoolDb`, valida ambas as assinaturas (`OfflineSignatureValidator`), verifica existência/posse/`PendingTransfer` (`AntiFraudEngine`), executa `settleOfflineTransfer` no `EvmTransactionProcessor` e exporta a taxa coletada via `OfflineTelemetry` (`offline_reconciliation_fees_collected`).

---

## 11. Configuração e Instalação

### 11.1 Pré-requisitos
- **.NET SDK 8.0** (para `D.AI-Chain` e `Orquestrador`) e **.NET SDK 9.0 + workload MAUI** (para `Dyson.AI`).
- **Node.js 20+** e **npm** (para `Orquestrador/dyson_web-main` e dashboards Vue).
- **Flutter SDK 3.x** (para `D.AI-Chain/frontend`).
- **Docker** e **Docker Compose v2** (para subir toda a stack integrada com MongoDB, Neo4j e Redis).
- **Foundry (`forge`)** (opcional, para compilar/testar `D.AI-Chain/src/Aethos.Contracts.L1`).

### 11.2 Variáveis de Ambiente
Copie o arquivo de exemplo na raiz e defina credenciais seguras:

```bash
cp .env.example .env
```

Variáveis suportadas:
- `MONGO_INITDB_ROOT_USERNAME` / `MONGO_INITDB_ROOT_PASSWORD`: credenciais do container `mongodb_db`.
- `NEO4J_AUTH`: autenticação do `neo4j_db` no formato `neo4j/<senha>`.
- `AETHOS_JWT_SECRET` (ou `Jwt:SecretKey`): chave simétrica JWT obrigatória em produção no `Aethos.Node`.
- `BlockchainSettings__DAIChainBaseUrl` / `DAICHAIN_BASE_URL`: URL do nó `D.AI-Chain` consumida pelo `Orquestrador` (padrão local `http://localhost:5097`, Docker `http://aethos-sequencer:5097`).
- `VITE_API_URL`: URL da API do Orquestrador para `Orquestrador/dyson_web-main` (padrão `http://localhost:5001/api`).

### 11.3 Execução via Docker Compose
```bash
# Sobe toda a stack (D.AI-Chain Sequencer/Validator, Orquestrador, MongoDB, Neo4j, Redis, dyson-web e daichain-frontend)
docker compose up -d --build

# Atalhos disponíveis via Makefile para o frontend Flutter Web (:8088)
make frontend-up
make frontend-logs
make frontend-smoke
```

### 11.4 Execução Local em Desenvolvimento
```bash
# 1. Nó D.AI-Chain (:5097)
dotnet restore D.AI-Chain/src/AethosLedger.sln
dotnet run --project D.AI-Chain/src/Aethos.Node/Aethos.Node.csproj

# 2. Orquestrador API (:5001)
dotnet restore Orquestrador/src.sln
dotnet run --project Orquestrador/Api/Api.csproj -- root 5001

# 3. Frontend Web React (dyson_web-main)
cd Orquestrador/dyson_web-main
npm install
npm run dev

# 4. Frontend Web Flutter (daichain_web)
cd D.AI-Chain/frontend
flutter pub get
flutter run -d chrome \
  --dart-define=ORCHESTRATOR_URL=http://localhost:5001/api \
  --dart-define=DAICHAIN_RPC_URL=http://localhost:5097 \
  --dart-define=CHAIN_ID=0xAE7
```

---

## 12. Utilização do Sistema

### Exemplos de Chamadas Diretas às APIs

**1. Verificar `ChainId` na `D.AI-Chain` (JSON-RPC 2.0):**
```bash
curl -s -X POST http://localhost:5097/ \
  -H "Content-Type: application/json" \
  -d '{"jsonrpc":"2.0","method":"eth_chainId","params":[],"id":1}'
# Esperado: {"jsonrpc":"2.0","id":1,"result":"0xAE7"}
```

**2. Registrar e autenticar usuário no `Orquestrador`:**
```bash
curl -s -X POST http://localhost:5001/api/session/register \
  -H "Content-Type: application/json" \
  -d '{"name":"Alice","email":"alice@dyson.ai","password":"SenhaForte123!"}'

curl -s -X POST http://localhost:5001/api/session/login \
  -H "Content-Type: application/json" \
  -d '{"email":"alice@dyson.ai","password":"SenhaForte123!"}'
```

**3. Consultar métricas Prometheus e saúde do nó `D.AI-Chain`:**
```bash
curl -s http://localhost:5097/health
curl -s http://localhost:5097/metrics | grep offline_reconciliation_fees_collected
```

**4. Reconciliação offline autenticada no `Orquestrador`:**
```bash
curl -s -X POST http://localhost:5001/api/wallet/offline-sync \
  -H "Authorization: Bearer <JWT>" \
  -H "Content-Type: application/json" \
  -d '{"payloadHash":"0xabc123","amount":100.0}'
# Retorna reconciliationFeePercent: 0.2, reconciliationFee: 0.2, netAmount: 99.8
```

---

## 13. Segurança e Confiabilidade

### Controles Implementados
- **Autenticação e Senhas:** `Orquestrador` utiliza JWT Bearer (`HS256`) validado com `Issuer`, `Audience` e `Lifetime`, além de hash de senhas via **PBKDF2** (`IPasswordHasher<User>`). O endpoint de desenvolvimento anônimo `/api/test-jwt` foi removido e o Swagger é exposto apenas em `Development`.
- **Autorização e Anti-IDOR:** Endpoints de escrita financeira (`WalletController`, `TokenController`, `MarketplaceController.BuyDtc`/`SellDtc`, `NodeController.RegisterNode`) exigem `[Authorize]` (com `Roles = "Admin"` em `mint-test-tokens` e `audit/ledger`). `WalletController.Transfer`, `PaymentRequestsController` e `PaymentKeysController` validam que a carteira autenticada (`wallet_address`) corresponde ao recurso acessado.
- **Integridade Criptográfica On-Chain/Offline:**
  - `AiWalletController.Transfer` exige assinatura ECDSA sobre a mensagem canônica `daichain:transfer:v1|{from}|{to}|{amount}|{nonce}`, bloqueando replay por nonce, valores negativos/zero e saldo insuficiente.
  - `OfflinePayloadSerializer.ComputePayloadHash` inclui `Amount` no digest SHA-256, impedindo adulteração de valor após assinatura.
  - `AntiFraudEngine` valida existência do serial, posse pelo `SenderAddress` e estado obrigatório `PendingTransfer`.
- **Hardening de Clientes:** `D.AI-Chain/frontend` remove recursivamente campos de chave privada das respostas HTTP (`stripPrivateKeys`) e aplica cabeçalhos OWASP/CSP via Nginx. `Dyson.AI` desabilita `android:allowBackup` e confia apenas em CAs de sistema (`network_security_config.xml`), restringindo cleartext estritamente a `localhost`/`127.0.0.1`/`10.0.2.2`. `Orquestrador/Administration` exige `[ValidateAntiForgeryToken]` no login.
- **Observabilidade e Resiliência:** `D.AI-Chain` expõe `/health` e `/metrics` (OpenTelemetry Prometheus, incluindo `Meter("Aethos.Offline.Mempool")`) e executa pipeline MediatR na ordem `AiContractGuardBehavior → ValidationBehavior → RetryBehavior` (Polly com backoff exponencial ignorando `ValidationException`).

### Alertas de Operação
- Arquivos de configuração de desenvolvimento (`Orquestrador/Api/appsettings.json`, `Orquestrador/compose.yaml`) contêm credenciais de ambiente local que **devem ser sobrescritas via variáveis de ambiente** antes de qualquer deploy.
- A cifra de WebSocket (`NodeClient` / `WebSocketCrypto`) ainda utiliza AES-CBC sem camada AEAD (GCM) — em produção, exige encapsulamento obrigatório sob **TLS (`wss://`)**.

---

## 14. Testes e Qualidade

| Suíte | Tecnologia | Escopo Coberto | Comando de Execução |
| :--- | :--- | :--- | :--- |
| **`D.AI-Chain` Unitários** | xUnit, Moq, FluentAssertions | **44 testes:** Value Objects, FixedPoint, determinismo de `ProofOfReasoning`, serialização/assinatura/anti-fraude offline, taxa de 0,2%, `GovernanceVoting`, `MerkleProofGenerator` (Solidity), `EthMethodRouter` (`0xAE7`) e segurança de `AiWalletController.Transfer`. | `dotnet test D.AI-Chain/src/Aethos.Tests.Unit/Aethos.Tests.Unit.csproj` |
| **`D.AI-Chain` Integração** | xUnit, Testcontainers.Redis | Cache de inferência contra Redis real em container. | `dotnet test D.AI-Chain/src/Aethos.Tests.Integration/Aethos.Tests.Integration.csproj` |
| **`Orquestrador` Unitários** | xUnit, Moq | **7 testes:** `TokenService` (geração/validação/claims), `SessionController` fallback EVM, `NodeClient` null-safety/Dispose, `ErrorHandlingMiddleware` JSON, atributos `[Authorize]`/`Admin`, anti-IDOR em `PaymentRequestsController` e taxa de 0,2% em `OfflineWalletService`. | `dotnet test Orquestrador/Orquestrador.Tests/Orquestrador.Tests.csproj` |
| **`dyson_web-main`** | TypeScript (`tsc`), Vite | Checagem estática de tipos e bundle de produção. | `npm --prefix Orquestrador/dyson_web-main run lint && npm --prefix Orquestrador/dyson_web-main run build` |
| **`D.AI-Chain/frontend`** | `flutter_test`, `flutter analyze` | **87 arquivos de teste** (unitários, widgets, router guards, acessibilidade, performance/bundle budget e fluxo E2E mockado) + CI em `.github/workflows/frontend-ci.yml`. | `make frontend-test` (ou `bash D.AI-Chain/frontend/tool/ci.sh`) |

---

## 15. Limitações e Estado Atual

Para máxima transparência técnica, a tabela abaixo separa rigorosamente o que está **implementado**, **parcial**, **experimental/stub** e **planejado**:

| Categoria | Itens Comprovados no Código |
| :--- | :--- |
| **Concluído / Funcional** | Motor de inferência local `DyscStorage` (`mmap` + SIMD NEON/AVX2), chat local e histórico SQLite em `Dyson.AI`; Auth/Sessão PBKDF2+JWT, proteção `[Authorize]`/anti-IDOR e grafo Neo4j no `Orquestrador`; validação criptográfica offline (`ecrecover`, `Amount` hash, `AntiFraudEngine`), determinismo de `ProofOfReasoning`, Merkle compatível com `EscapeHatch.sol` e `eth_chainId = 0xAE7` na `D.AI-Chain`; portal `D.AI-Chain/frontend` e build de `dyson_web-main`. |
| **Parcialmente Implementado** | **Pagamentos Offline (DOPP):** pipeline de validação e contratos prontos na `D.AI-Chain`, mas `OfflineWalletService` do Orquestrador ainda não encaminha automaticamente para o nó `D.AI-Chain` e não há driver físico BLE/NFC no `Dyson.AI`. **Marketplace:** ordens autenticadas funcionando, mas preço de mercado é gerado sinteticamente em memória. **RAG no Android:** requer empacotar `Models/Bert/model.onnx` como `MauiAsset` para evitar fallback vetorial. **Persistência Web (`D.AI-Chain/frontend`):** sessão, contatos e preferências vivem apenas em RAM (perdidos no F5). |
| **Experimental / Stub / Mock** | **Persistência da `D.AI-Chain`:** `RocksDbStore` e `MongoDbService` (`FakeCollection<T>`) operam em RAM. **Consenso e EVM geral:** `Sequencer`, `ConsensusService`, `SlashingService` e `EvmTransactionProcessor` (exceto `settleOfflineTransfer`/`revertExpiredTransfer`) são stubs. **LSTM ONNX:** `LstmNetwork.ImportFromOnnx` descarta pesos ONNX; `Aethos.Core.AI.LSTM` não está acoplado ao `Aethos.Node`. **UI MAUI:** `Views/MainPage.xaml.cs` desvia sempre para `AppShell` (isolando `LoginPage`/`RegisterPage`), `BankPage` e `NodeSettingsPage` são mocks estáticos. **Protótipos:** `Orquestrador/UIUX` e `Orquestrador/WinApp` não possuem integração com backend; `Aethos.Presentation.Admin` e `Aethos.Tests.Performance` são templates vazios. |
| **Planejado (Não Implementado)** | Execução completa de bytecode EVM, consenso distribuído P2P com slashing real, treino/backpropagation completo on-device no `DyscStorage`, transporte físico BLE 5.2 / NFC HCE para DOPP, MFA/recuperação de senha no Orquestrador, DEX Swap/Pools e conector Web3 injetado (`window.ethereum`) real em `D.AI-Chain/frontend`. |

---

## 16. Possibilidades de Evolução

1. **Persistência Real na `D.AI-Chain`:** Substituir `RocksDbStore` e `FakeCollection<T>` por RocksDB nativo ou SQLite/PostgreSQL/MongoDB real, com liquidação efetiva da taxa de `0,2%` para a tesouraria dos validadores.
2. **Fechamento do Pipeline Offline Ponta a Ponta:** Conectar `Orquestrador/Services/OfflineWalletService` à `D.AI-Chain` (via JSON-RPC `aethos_submitOfflineTransaction` ou endpoint REST dedicado) e implementar a camada de transporte BLE/NFC no cliente móvel.
3. **Consolidação de Frontends Web:** Unificar os múltiplos painéis web (`D.AI-Chain/frontend`, `Orquestrador/dyson_web-main`, `Aethos.UI.Dashboard`, `Aethos.Presentation.Dashboard`) em uma arquitetura única com persistência segura de sessão (`sessionStorage`/cookies `HttpOnly`) e suporte real a Web3 injetado.
4. **Integração Completa do App `Dyson.AI` (MAUI):** Destravar o fluxo opcional de login/registro em `MainPage.xaml.cs`, conectar `BankPage` e `NodeSettingsPage` ao `Orquestrador` e empacotar `Models/Bert/model.onnx` como `MauiAsset` no Android.
5. **Segurança Avançada em Trânsito e Gestão de Segredos:** Migrar o protocolo WebSocket de AES-CBC para AES-GCM (AEAD) sobre `wss://`, adotar um cofre de segredos em produção e manter a suíte de testes de integração (`Testcontainers`, `flutter test`, `forge test`) executando em CI a cada PR.

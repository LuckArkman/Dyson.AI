# Sprint 33 — NFT gallery + contracts lab (read-mostly) (C08 • C09 P3)

## 1. Visão Geral e Objetivos

* **Objetivo:** Implementar a Galeria de NFTs e colecionáveis da carteira conectada à rede DAI Chain (C08) e o laboratório experimental de contratos inteligentes e neurais (C09 • Smart/AI Contracts Lab), comunicando-se com os controladores da chain RPC na porta `:5097`.
* **Critério de Aceite (AC):** **Gallery não crasha se API down.** Degradação graciosa e tolerância a falhas: quando o nó da blockchain ou a API `:5097` estiver inacessível, a UI não estoura exceção e exibe uma tela amigável de recuperação ("Nó da Rede Indisponível") com botão "Tentar Novamente".
* **Stack & Padrões:** Flutter Web 3.x, Flutter Riverpod 2.6, GoRouter 14.8, Dark Theme institucional (`DaiChainColors`, `DaiChainTheme`, `GlassPanel`, `PrimaryButton`).

---

## 2. Componentes e Arquitetura Criados

### 2.1 Modelos de Domínio
* `NftItem` (`lib/domain/nft/nft_item.dart`): modelo tipado com `tokenId`, `name`, `description`, `metadataUri`, `amountOwned`, gerador determinístico de imagens e formatação amigável de identificadores (`shortTokenId`).
* `ContractDebugInfo` e `AiContractSummary` (`lib/domain/contracts/contract_model.dart`): modelos para telemetria de contratos neurais na Camada 2 (L2 PoA), cobrindo `health`, `lstmActivationsThisEpoch`, `divergenceFlags`, `stateHash` e metadados de implantação.

### 2.2 Cliente de Rede Chain (`lib/data/network/chain_api.dart`)
* `ChainApi`: cliente HTTP centralizado para a porta `:5097` (`AppConfig.current.daichainRpcUrl`):
  - `getWalletNfts(address)`: consome `GET /api/nft/wallet/{address}` com fallback para 404 (carteira vazia) e mapeamento de falhas de rede.
  - `getContractDebugInfo(address)`: consome `GET /api/ai-contract/{address}/debug`.
  - `executeContractSimulation(...)`: consome `POST /api/ai-contract/execute` para simulações determinísticas de inferência no motor L2.
  - Tratamento de `SocketException`, `ClientException` e timeouts mapeados para `NetworkException`.

### 2.3 Repositórios e Notifiers
* `NftGalleryNotifier` (`lib/data/repositories/nft_repository.dart`):
  - Gerencia o ciclo de vida da busca de colecionáveis por carteira.
  - Suporta estado resiliente: `isApiDown: true` quando ocorre falha de conexão com a porta 5097, preservando a integridade da árvore de widgets sem quebras de execução (**AC**).
* `ContractsLabNotifier` (`lib/data/repositories/contracts_lab_repository.dart`):
  - Catálogo canônico de contratos para testes (`NeuralNetCore_v1`, `AutonomousRiskEvaluator_PoA`, `ForexRateSanitizer_Stub`).
  - Consulta de telemetria L2 em tempo real e simulação de inferência.

### 2.4 Telas e Interface Visual
* `NftGalleryPage` (`lib/features/nft/nft_gallery_page.dart`):
  - Barra superior de busca/seletor de carteira com botão de recarregar.
  - Grade responsiva com cards Glassmorphism exibindo avatar gerado, badges de quantidade, nome e botão de cópia de Token ID.
  - Empty state amigável quando a carteira não possui NFTs.
  - Card responsivo em `SingleChildScrollView` para estado offline da chain (`isApiDown`), informando que os tokens permanecem seguros e permitindo novas tentativas com um clique.
* `ContractsLabPage` (`lib/features/contracts/contracts_lab_page.dart`):
  - **Warning Lab:** Banner de aviso institucional proeminente alertando que é um ambiente de pesquisa e validação L2 (operações read-mostly e simulações determinísticas).
  - Seleção interativa de contratos neurais, métricas de ativação LSTM, verificação de divergência de consenso e simulação de inferência.
* `_ActiveWalletCard` (`lib/features/wallet/wallet_page.dart`):
  - Novos botões de acesso direto adicionados à carteira ativa: "NFTs (C08)" e "AI Lab (C09)".
* `GoRouter` (`lib/app/router.dart`):
  - Novas rotas registradas no `ShellRoute`: `/wallet/nfts`, `/nfts`, `/contracts`, `/lab/contracts`.

---

## 3. Cobertura de Testes (TDD)

Foram implementados 11 testes dedicados para a Sprint 33:

1. **`test/data/network/chain_api_test.dart`**:
   - Parse correto de DTO com múltiplos NFTs na carteira.
   - Retorno de lista vazia para carteira inexistente ou HTTP 404.
   - Parse de DTO de telemetria de depuração de contrato L2 (`/debug`).
   - Lançamento correto de exceção tipada em caso de falha de rede ou HTTP 500.
2. **`test/features/nft/nft_gallery_test.dart`**:
   - Renderização correta da lista e cartões de NFTs quando a API retorna dados.
   - Exibição de empty state informativo quando a carteira não possui colecionáveis.
   - **`AC Sprint 33: Gallery NÃO crasha se a API (:5097) estiver down`**: simula nó da blockchain offline e valida que a interface renderiza o aviso "Nó da Rede Indisponível" e o botão de retry com 0 exceções não tratadas.
3. **`test/features/contracts/contracts_lab_test.dart`**:
   - Renderização do **Warning Lab banner** e lista de contratos experimentais registrados.
   - Alternância dinâmica do contrato selecionado na interface.
   - Consulta e renderização de métricas de telemetria L2 (saúde, ativações LSTM, flags de divergência).
   - Execução de simulação determinística de inferência com exibição de resultado e hash de transação.

---

## 4. Resultados da Validação

* **Análise Estática (`flutter analyze`):** **0 issues** encontrados.
* **Testes Automatizados (`flutter test`):** **340/340 testes passando (100%)**.
* **Build Web de Produção (`flutter build web --release`):** Compilação concluída com sucesso em 62.3s.

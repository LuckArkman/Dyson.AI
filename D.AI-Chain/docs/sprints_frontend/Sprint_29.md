# Sprint 29 — DEX Gap Adapter + Unavailable Surfaces

## 1. Resumo Executivo

- **Objetivo:** Implementar os requisitos **T08/T09 honestos** e a interface `SwapPort` com adapter stub de indisponibilidade explícita, encerrando formalmente a **Fase F (Expansão FX & Derivativos)**.
- **Escopo:**
  1. Criação do contrato de domínio [`SwapPort`](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/frontend/lib/domain/trade/swap_port.dart) e exceção canônica `FeatureUnavailableException`.
  2. Documentação detalhada dos DTOs de referência DEXLiquidity (`SwapRoute`, `SwapQuote`, `LiquidityPoolInfo`) para a futura Fase G (DEX/AMM multilateral on-chain).
  3. Criação do adapter [`UnavailableSwapAdapter`](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/frontend/lib/data/adapters/unavailable_swap_adapter.dart), que lança `FeatureUnavailableException` em 100% dos métodos de consulta ou execução.
  4. Configuração de superfície institucional honesta para Swap na [`FeatureUnavailablePage.swap()`](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/frontend/lib/features/common/feature_unavailable_page.dart), exibindo metadados técnicos de roadmap (`DAICHAIN-AMM-F02`, `EVM AMM Router Contract`).
  5. Roteamento GoRouter para `/swap` e `/trade/swap`, mapeamento de shell institucional na aba de Negociação e botão de atalho transparente em [`TradePage`](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/frontend/lib/features/trade/trade_page.dart).
  6. Testes unitários do stub e testes de widget de interface.
- **Status:** **Concluída com Sucesso (100% dos testes aprovados, build de produção validado, Fase F concluída).**
- **Critério de Aceitação Crítico (AC):** **Nenhum caminho executa swap fake ou simulação de liquidação**. Toda tentativa de swap via adapter ou navegação informa honestamente a ausência de pools on-chain e aponta para a fila do backlog AMM.

---

## 2. Decisões de Arquitetura e Engenharia

### 2.1. Gap Analysis AMM (Sem Pools de Liquidez no Backend)
- O ecossistema atual da DAI Chain dispõe dos serviços:
  - **DAI Chain Core RPC (:5097):** Ledger PoA, blocos, transações de saldo, transferências diretas.
  - **Orquestrador de Liquidez (:5001):** API REST Marketplace com endpoints de livro/ordens spot bilaterais (`/Marketplace/buy`, `/Marketplace/sell`, `/Marketplace/trades`).
- **Constatação Crítica:** Não existem contratos inteligentes AMM (estilo Uniswap Router/Pair/Factory) nem pools de liquidez multilateral `x * y = k` implantados na rede neste estágio.
- **Diretriz de Compliance:** Jamais gerar transações simuladas ("fake swaps"), queimas de token fictícias ou telas enganosas com botões "Swap" que criam débito sem contraparte real.

### 2.2. Contrato de Domínio Hexagonal `SwapPort`
- Definido em [`lib/domain/trade/swap_port.dart`](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/frontend/lib/domain/trade/swap_port.dart):
  - Interface pura com os métodos essenciais de um AMM: `getQuote`, `executeSwap`, `getLiquidityPools`, `addLiquidity`, `removeLiquidity`.
  - Exceção especializada `FeatureUnavailableException`:
    ```dart
    class FeatureUnavailableException implements Exception {
      final String featureCode; // ex: 'T08' ou 'T09'
      final String featureName;
      final String reason;
      final String? backlogTicket; // ex: 'DAICHAIN-AMM-F02'
      ...
    }
    ```
  - DTOs de especificação técnica para a Fase G:
    - `SwapRoute`: Par de tokens, fee tier (bps) e endereços de pool.
    - `SwapQuote`: Quantidade estimada de saída, slippage máximo, taxa do protocolo e rota ótima.
    - `LiquidityPoolInfo`: Reserva de token A, reserva de token B, fornecimento total de LP tokens e volume 24h.

### 2.3. Implementação Guardiã `UnavailableSwapAdapter`
- Implementado em [`lib/data/adapters/unavailable_swap_adapter.dart`](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/frontend/lib/data/adapters/unavailable_swap_adapter.dart):
  - Todos os métodos lançam incondicionalmente `FeatureUnavailableException`.
  - Injetado via Riverpod provider `swapPortProvider`.

### 2.4. Superfície Visual Honesta de Indisponibilidade
- Em [`lib/features/common/feature_unavailable_page.dart`](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/frontend/lib/features/common/feature_unavailable_page.dart):
  - Factory constructor `FeatureUnavailablePage.swap()` com explicações técnicas e amigáveis.
  - Indicação explícita de `T08/T09` e ticket de backlog `DAICHAIN-AMM-F02`.
  - Botão de ação primária "Ir para Mercado Spot" que guia o usuário com segurança para [`/trade`](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/frontend/lib/features/trade/trade_page.dart).

---

## 3. Matriz de Critérios de Aceitação (AC)

| Item | Critério Exigido | Status | Evidência nos Testes |
|---|---|---|---|
| **AC01** | `UnavailableSwapAdapter.getQuote()` lança `FeatureUnavailableException` (T08) | **Aprovado** | `swap_port_test.dart` (Test 1) |
| **AC02** | `UnavailableSwapAdapter.executeSwap()` lança `FeatureUnavailableException` e **nunca executa swap fake** | **Aprovado** | `swap_port_test.dart` (Test 2) |
| **AC03** | Funções de liquidez (`getLiquidityPools`, `addLiquidity`, `removeLiquidity`) lançam exceção T09 | **Aprovado** | `swap_port_test.dart` (Test 3, 4 & 5) |
| **AC04** | DTOs de especificação DEXLiquidity possuem integridade estrutural e tipagem estrita | **Aprovado** | `swap_port_test.dart` (Test 6) |
| **AC05** | Rota `/swap` renderiza `FeatureUnavailablePage` com código T08/T09 e ticket `DAICHAIN-AMM-F02` | **Aprovado** | `swap_page_test.dart` (Test 1) |
| **AC06** | Rota `/trade/swap` renderiza idêntica barreira transparente de indisponibilidade | **Aprovado** | `swap_page_test.dart` (Test 2) |
| **AC07** | A interface não contém botões ou fluxos que executem swap fake | **Aprovado** | `swap_page_test.dart` (Test 3) |
| **AC08** | Botão primário na tela de indisponibilidade redireciona o usuário para o Mercado Spot (`/trade`) | **Aprovado** | `swap_page_test.dart` (Test 4) |

---

## 4. Testes e Qualidade

- **Testes Unitários do Port e Adapter (Sprint 29):**
  - Arquivo: [`test/domain/trade/swap_port_test.dart`](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/frontend/test/domain/trade/swap_port_test.dart)
  - Resultado: **6/6 testes aprovados (100%)**.
- **Testes de Superfície e Rota Swap (Sprint 29):**
  - Arquivo: [`test/features/trade/swap_page_test.dart`](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/frontend/test/features/trade/swap_page_test.dart)
  - Resultado: **4/4 testes aprovados (100%)**.
- **Regressão Global:**
  - Total de testes no front-end: **292/292 testes aprovados (100% de sucesso)**.
- **Análise Estática (`flutter analyze`):**
  - Resultado: **No issues found! (0 warnings, 0 errors)**.
- **Build Web de Produção (`flutter build web --release`):**
  - Resultado: Compilado com sucesso.

---

## 5. Fechamento da Fase F

Com a conclusão da Sprint 29:
- **Sprint 26:** Pesquisa Forex vs on-chain + ADR produto (`ADR_FOREX_SCOPE.md` aprovado com escopo Spot Honest e Shell Guarded).
- **Sprint 27:** Trading Shell UI implementada sob feature flag `FEATURE_FOREX_SHELL`, com layouts responsivos, tabs dinâmicas e visual institucional.
- **Sprint 28:** Order Ticket panel conectando ordens Spot a Mercado exclusivamente aos fluxos existentes de Buy/Sell, bloqueando ordens Limit/Stop.
- **Sprint 29:** Interface `SwapPort` e adapter stub honesto T08/T09 protegendo o usuário contra swaps simulados e definindo o backlog AMM (`DAICHAIN-AMM-F02`).

A **Fase F (Expansão FX & Derivativos)** está oficialmente **encerrada e homologada**.

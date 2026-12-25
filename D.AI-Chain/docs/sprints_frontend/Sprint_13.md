# Relatório de Execução — Sprint 13: Saldo e Portfólio (W03)

**Data:** 26 de Outubro de 2026  
**Status:** Concluído com Sucesso  
**Versão:** 1.0.0  
**Ambiente:** Lab / Homologação / Web3 Local  
**Objetivo do Plano:** `W03` — Saldo disponível vs pendências em cache local, cards por ativo, skeleton loading e estratégia Dual-Source.

---

## 1. Escopo Entregue

1. **Aritmética Segura de Centavos (`AmountCents`):**
   - Eliminação total de erros de ponto flutuante IEEE-754 através de representação monetária canônica em centavos inteiros (`int64`).
   - Parsing flexível de strings e números com ponto ou vírgula (`1.250,50` ou `1250.5` $\to$ `125050` centavos).
   - Formatação padrão brasileira `pt-BR` com símbolo opcional (`DTC 1.250,50`).
2. **Modelos de Domínio Reativos:**
   - [AssetBalance](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/frontend/lib/domain/wallet/asset_balance.dart): Atributos `baseCents`, `committedOutgoingCents`, `pendingIncomingCents`, `availableCents`, flags `isNative`, `hasCommitted`.
   - [PortfolioState](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/frontend/lib/domain/wallet/portfolio_state.dart): Lista de ativos, totalizadores consolidados, flags `isLoading` e `isRefreshing`, e rastreamento de proveniência de dados (`source: orchestrator | chain | fallback_zero`).
3. **Repositório e Notifier Dual-Source (`BalanceRepository` & `PortfolioNotifier`):**
   - **Fonte Primária:** Orquestrador Proxy (`POST /Wallet/balance`).
   - **Fonte Secundária / Fallback:** Leitura On-Chain RPC (`0xAE7`) ou fallback local estruturado.
   - Cache de pendências locais em voo (*committed outgoing transactions*) para prevenção de double-spend no cliente.
4. **Componentes Visuais de Alta Fidelidade:**
   - [BalanceSkeleton](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/frontend/lib/ui/components/balance_skeleton.dart): Shimmer skeleton loading suave para evitar layout shift durante o carregamento.
   - **Card de Saldo Consolidado:** Totalizador com destaque para saídas em voo (`- DTC 100,00`) e entradas pendentes (`+ DTC 50,00`).
   - **Cards Individuais por Ativo:** Suporte a `DTC`, `ETH`, `USDT`, `USDC` com ícones específicos e badges de status.
   - **Empty State:** Tratamento gracioso para carteiras sem saldo ativo (*"Carteira sem saldo ativo"*).
   - **Botão de Refresh com Feedback:** Atualização manual silenciosa com spinner local sem redefinir a UI.
5. **Documentação Formal:**
   - [BALANCE_MERGE_FORMULA.md](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/docs/BALANCE_MERGE_FORMULA.md): Especificação matemática e técnica da fórmula de merge, precedência dual-source e ciclo de vida de pendências.

---

## 2. A Fórmula Canônica de Merge

$$\text{AvailableCents} = \max\left(0, \text{BaseCents} - \text{CommittedOutgoingCents}\right)$$

- **Prevenção de Double-Spend:** Impede que o usuário tente gastar fundos que já foram despachados em transações recém-assinadas ainda não mineradas.
- **Não-Negatividade Estrita:** O operador $\max(0, \dots)$ garante que discrepâncias locais temporárias nunca exibam saldo negativo na interface.

---

## 3. Cobertura de Testes (TDD & Regressão)

Total de testes no projeto após a Sprint 13: **105 testes (100% PASS)**.

| Suíte de Teste | Arquivo | Testes | Status |
|---|---|:---:|:---:|
| **AmountCents Unit** | [amount_cents_test.dart](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/frontend/test/core/money/amount_cents_test.dart) | 3 | PASS |
| **BalanceRepository Unit** | [balance_repository_test.dart](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/frontend/test/data/repositories/balance_repository_test.dart) | 3 | PASS |
| **Portfolio Widget** | [portfolio_widget_test.dart](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/frontend/test/features/wallet/portfolio_widget_test.dart) | 4 | PASS |
| **Demais Módulos (Auth, Shell, Profile, Wallet, EIP-191)** | Testes de regressão | 95 | PASS |
| **Total do Projeto** | — | **105** | **PASS** |

---

## 4. Critérios de Aceite (AC) Cumpridos

- [x] **AC-1:** Saldo exibido em lab via proxy do Orquestrador com cards individuais (`DTC`, `ETH`, `USDT`, `USDC`).
- [x] **AC-2:** Skeleton loading durante requisição inicial para estabilidade visual (zero layout shift).
- [x] **AC-3:** Fórmula de merge implementada com dedução de saídas em voo (`committedOutgoingCents`).
- [x] **AC-4:** Empty wallet tratada graciosamente sem quebras, erros ou NPEs.
- [x] **AC-5:** Botão de refresh reativo funcionando e integrado ao `PortfolioNotifier`.
- [x] **AC-6:** Documentação técnica [BALANCE_MERGE_FORMULA.md](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/docs/BALANCE_MERGE_FORMULA.md) criada.

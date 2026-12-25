# Sprint 26 — Pesquisa Forex vs On-Chain + ADR Produto

## 1. Resumo Executivo

- **Objetivo:** Definir e aprovar o Architectural Decision Record (**ADR**) balizando o que a DAI Chain **pode e deve** oferecer em termos de experiência de negociação profissional (*Trading Shell*) versus corretoras centralizadas (CEX) e corretoras de câmbio tradicional (Forex/FX).
- **Escopo:** Documento de análise técnica, arquitetural e regulatória; checklist de compliance internacional (CVM, Bacen, MiCA, CFTC); sem introdução de código executável fictício ou enganoso.
- **Status:** **Concluída com Sucesso (ADR Aprovado: `GO SHELL WITH STRICT SPOT RESTRICTIONS`).**
- **Documento Gerado:** [`D.AI-Chain/docs/sprints_frontend/ADR_FOREX_SCOPE.md`](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/docs/sprints_frontend/ADR_FOREX_SCOPE.md).
- **Handoff:** Autorizado o avanço para a **Sprint 27 — Trading shell UI (feature-flagged)**.

---

## 2. Análise Técnica e de Lacunas (Gaps §4)

1. **Capacidades Reais da DAI Chain:**
   - Ledger com nó RPC EVM (:5097), Orquestrador REST (:5001).
   - Liquidação spot instantânea de tokens nativos (`DTC/USD`).
   - Cotação determinística e prévias com garantia de preço temporária (45s).
2. **Lacunas Confirmadas no Backend (Ausências Estruturais):**
   - **Sem engine de margem:** Não há custódia colateralizada nem motor de liquidação forçada.
   - **Sem alavancagem:** A rede não possui emissão de crédito nem contratos derivativos sintéticos.
   - **Sem pares fiat puros:** Não há oráculos interbancários para pares como EUR/USD, GBP/USD, USD/JPY.
   - **Sem matching engine de alta frequência:** As ordens do Marketplace são ordens diretas contra liquidez de nós/orquestrador, não contra um book de ordens ECN/STP de terceiros.
3. **Decisão:**  
   Não simular mecanismos financeiros inexistentes no front-end. O front-end Flutter Web deve primar pela transparência e integridade regulatória, oferecendo uma estação de trabalho rica (Trading Shell) conectada com segurança aos fluxos spot existentes.

---

## 3. Checklist de Revisão e Critérios de Aceitação (AC)

| Item de Avaliação | Critério Exigido | Status | Evidência no ADR |
|---|---|---|---|
| **ADR Formatado** | Documento estruturado com contexto, alternativas e decisão | **Aprovado** | [`ADR_FOREX_SCOPE.md`](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/docs/sprints_frontend/ADR_FOREX_SCOPE.md) §1 |
| **Matriz Comparativa** | Comparar DAI Chain vs CEX vs Corretoras FX | **Aprovado** | [`ADR_FOREX_SCOPE.md`](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/docs/sprints_frontend/ADR_FOREX_SCOPE.md) §2 |
| **Checklist Regulatório** | Mapear CVM, Bacen, MiCA e CFTC/SEC | **Aprovado** | [`ADR_FOREX_SCOPE.md`](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/docs/sprints_frontend/ADR_FOREX_SCOPE.md) §3 |
| **Matriz de Riscos** | Avaliar riscos legais, operacionais e de engenharia | **Aprovado** | [`ADR_FOREX_SCOPE.md`](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/docs/sprints_frontend/ADR_FOREX_SCOPE.md) §4 |
| **Decisão Conclusiva** | Parecer binário (`go shell` vs `no-go`) | **Aprovado** | `GO SHELL WITH STRICT SPOT RESTRICTIONS` (§5) |
| **Diretrizes para Sprint 27** | Especificação clara do layout e da flag `FEATURE_FOREX_SHELL` | **Aprovado** | [`ADR_FOREX_SCOPE.md`](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/docs/sprints_frontend/ADR_FOREX_SCOPE.md) §6 |
| **Sem Código de Execução** | Garantir que nenhum código fake de FX foi gerado | **Aprovado** | Zero código executável novo; integridade do repositório mantida |

---

## 4. Estado da Suíte de Testes e Build

A integridade do front-end Flutter Web permanece 100% preservada:
- **`flutter analyze`:** 0 problemas encontrados.
- **`flutter test`:** 269/269 testes aprovados (100% de sucesso).
- **`flutter build web --release`:** Compilação limpa.

---

## 5. Próximos Passos

Com a aprovação formal do ADR sob o parecer `GO SHELL`, o pipeline avança para a **Sprint 27 — Trading shell UI (feature-flagged)**:
- Implementação da rota `/trading` protegida pela feature flag `FEATURE_FOREX_SHELL`.
- Construção do layout desktop responsivo (Watchlist + Gráfico + Ticket Spot).
- Proteção estrita contra qualquer seletor de margem ou alavancagem.

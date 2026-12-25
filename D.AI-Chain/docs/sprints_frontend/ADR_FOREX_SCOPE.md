# Architectural Decision Record (ADR) — Escopo Forex vs. On-Chain Spot (DAI Chain)

**Status:** APROVADO (`GO SHELL WITH STRICT SPOT RESTRICTIONS`)  
**Data:** 26 de Outubro de 2026  
**Autor:** Equipe de Arquitetura & Engenharia DAI Chain / Aethom  
**Decisores:** Tech Lead, Arquiteto de Software, Especialista em Compliance & Produto  
**Contexto:** Fase F — Pesquisa e Expansão (Sprint 26)  

---

## 1. Contexto e Declaração do Problema

A DAI Chain foi concebida e implementada como uma infraestrutura de registro distribuído (Distributed Ledger) e orquestração de liquidação de tokens proprietários (DTC — DAI Token Core, AETHOM). O ecossistema atual conta com:
1. **Nó RPC Ethereum-compatible** (`:5097`) com suporte a contas, transações assinadas e contratos EVM.
2. **API Orquestrador** (`:5001`) com serviços de carteira (`WalletController`), tokens (`TokenController`) e mercado spot simplificado (`MarketplaceController`).
3. **Módulo de Negociação Spot** (Fase E, Sprints 21 a 25) cobrindo cotações determinísticas, compra/venda instantânea com débito/crédito em carteira e histórico de transações.

No entanto, no planejamento de produto e na linguagem visual corporativa de interfaces financeiras ("Forex-like", "Trading Terminal"), surge a demanda de prover uma interface rica para operadores profissionais (Watchlist, gráficos de velas / OHLCV avançados, livro de ofertas, ticket de ordem rápida).

**Problema:**  
O que a DAI Chain **pode e deve** legitimamente oferecer aos seus usuários em sua interface web, distinguindo-se categoricamente de uma corretora centralizada tradicional (CEX) ou de uma corretora de câmbio / margem internacional (Forex / CFD Broker)? Quais são os limites legais, regulatórios e arquiteturais para evitar a introdução de uma interface enganosa que prometa execução financeira inexistente?

---

## 2. Comparativo Técnico & Arquitetural

| Dimensão | DAI Chain (Arquitetura Atual) | CEX Cripto (ex: Binance, Coinbase) | Corretora FX Tradicional (ex: OANDA, IG) |
|---|---|---|---|
| **Natureza da Operação** | Spot descentralizado / orquestrado em ledger próprio. | Spot e derivativos com custódia centralizada interna. | Contratos por Diferença (CFD) ou câmbio balcão (OTC). |
| **Custódia dos Fundos** | Auto-custódia na carteira do usuário (`0x...`) e liquidação on-chain. | Custódia fechada da exchange (hot/cold wallets compartilhadas). | Custódia fiat em contas bancárias segregadas ou omnibus. |
| **Pares de Negociação** | Tokens nativos da rede (`DTC/USD`, `AETHOM/USD`). | Centenas de pares cripto/fiat com alta liquidez externa. | Moedas fiat soberanas (`EUR/USD`, `GBP/USD`, `USD/JPY`). |
| **Livro de Ofertas (Order Book)** | Cotação automatizada / pool de liquidez direta (Marketplace). | Matching engine centralizado de alta frequência (milhões ops/s). | ECN / STP ou formador de mercado (B-Book) contra o cliente. |
| **Margem e Alavancagem** | **Inexistente.** Não há motor de margem, garantia ou liquidação. | Suportada (1x a 125x) com cross/isolated margin. | Suportada (30x a 500x) regulada por jurisdição. |
| **Tipos de Ordem** | Market Buy / Market Sell instantâneo. | Market, Limit, Stop-Loss, Trailing Stop, OCO, TWAP. | Market, Limit, Stop, Trailing Stop, GTC, IOC. |
| **Oráculos de Preço** | Cotação interna do Orquestrador / nós validadores. | Agregadores de liquidez global e oráculos descentralizados. | Provedores interbancários de liquidez (Tier 1 banks). |

---

## 3. Checklist Regulatório & Compliance Internacional

A oferta de interfaces ou mecanismos de "Forex" e "Derivativos" atrai rigorosa supervisão regulatória global. A tabela abaixo sintetiza os requisitos e restrições mandatórias:

### 3.1 Brasil (CVM e Banco Central do Brasil)
- [x] **Marco Legal dos Criptoativos (Lei nº 14.478/2022):** A DAI Chain opera como prestadora de serviços de ativos virtuais (PSAV) no que tange à transferência e custódia de tokens nativos de utilidade.
- [!] **Parecer de Orientação CVM nº 40/2022:** A oferta pública de contratos derivativos, futuros ou operações marginais referenciadas em ativos virtuais ou moedas estrangeiras é prerrogativa exclusiva de intermediários autorizados pela CVM/B3.
  - **Diretriz:** É expressamente proibido oferecer no front-end botões ou labels de "Alavancagem", "Margem", "Venda a Descoberto (Short)" ou "Contrato Futuro".
- [x] **Regulação Cambial (Bacen Resolução nº 4.942):** Operações com pares de moedas soberanas (ex: EUR/BRL, USD/BRL) exigem instituição autorizada a operar em câmbio. A DAI Chain não faz intermediação de câmbio fiat, limitando-se a tokens sobre blockchain.

### 3.2 União Europeia (MiCA — Markets in Crypto-Assets)
- [x] **Classificação de Tokens:** O DTC enquadra-se como *Utility Token* / ativo criptográfico não referenciado em cesta de moedas (non-ART / non-EMT).
- [!] **Restrição de Derivativos (MiFID II):** Qualquer instrumento que replique Forex sob forma de CFD é classificado como instrumento financeiro sujeito à licença MiFID II. A DAI Chain não emite nem intermedia CFDs.

### 3.3 Estados Unidos (CFTC e SEC)
- [!] **Commodity Exchange Act (CEA):** A oferta de varejo para transações em moeda estrangeira alavancada ou margem (Retail Forex Transactions) requer registro formal como FCM (Futures Commission Merchant) ou RFED (Retail Foreign Exchange Dealer).
  - **Diretriz:** A plataforma Web jamais deve disponibilizar alavancagem para usuários de varejo.

---

## 4. Matriz de Riscos de Produto e Engenharia

| Risco | Probabilidade | Impacto | Mitigação Técnica / Arquitetural |
|---|---|---|---|
| **Risco 1: UI Enganosa (Deceptive UI)**<br>Exibir ticket de ordem com alavancagem ou pares fiat que a rede não executa. | Média | **Crítico** | Proibir na raiz componentes de margem, posições abertas ou pares não suportados. Limitar o ticket às APIs reais do Marketplace. |
| **Risco 2: Reenquadramento Regulatório**<br>Órgãos reguladores autuarem a plataforma por oferta irregular de derivativos. | Alta (se houvesse alavancagem) | **Crítico** | Parecer formal de não-oferta de derivativos; rotulagem explícita de ambiente Spot; termos de uso e avisos de risco de ativos criptográficos. |
| **Risco 3: Expectativa de Livro Profissional**<br>Usuário esperar execução de ordens Limit com garantia de preço em orderbook profundo. | Média | Médio | Rotular com clareza a mecânica do Marketplace (precificação orquestrada / instantânea); exibir badge **Lab/Mock** e status real dos endpoints. |
| **Risco 4: Débito Técnico no Front-end**<br>Criar estado complexo de posições, margem de manutenção e liquidation call sem suporte no C#. | Alta | Alto | Não criar modelos, stores ou controladores fictícios de P&L ou margem. Manter o código alinhado 100% às entidades do domínio. |

---

## 5. Decisão Arquitetural Formal

### Veredito: **`GO SHELL WITH STRICT SPOT RESTRICTIONS`**

Aprovamos o desenvolvimento do **Trading Shell** (Fase F — Sprints 27 e 28), condicionado rigorosamente às seguintes restrições inegociáveis:

1. **Permitido (Escopo da Sprint 27 & 28):**
   - **Trading Shell Desktop Layout:** Área de trabalho refinada sob rota `/trading`, reunindo em tela única: Watchlist de pares disponíveis (`DTC/USD`), Gráfico interativo (candles/sparkline) e Ticket de Operação.
   - **Feature Flag Mandatória:** O shell é ativado exclusivamente via variável de ambiente / flag de compilação `FEATURE_FOREX_SHELL` (por padrão `false` em produção até validação de produto). Se desativada, a rota `/trading` exibe tela institucional informando a indisponibilidade ou redireciona para `/trade`.
   - **Execução Real Spot:** O ticket de operação é estritamente integrado aos fluxos já testados e homologados de **Compra e Venda Spot** (`MarketplaceController` / `TradeRepository`), reaproveitando as máquinas de estado de preview, cálculo de taxas e liquidação instantânea.

2. **Terminantemente Proibido (Fora de Escopo / No-Go):**
   - **Zero Alavancagem:** Nenhum seletor de leverage (ex: 2x, 5x, 10x, 100x).
   - **Zero Margem / Posições:** Nenhuma aba de "Posições Abertas", "Margem de Manutenção" ou "Chamada de Margem".
   - **Zero Pares Fiat Fictícios:** Não incluir pares como `EUR/USD`, `USD/JPY` ou `GBP/USD` enquanto não houver contratos inteligentes ou oráculos de FX integrados no nó RPC.
   - **Zero Ordens Avançadas Simuladas:** Ordens do tipo *Limit*, *Stop-Loss* ou *Take-Profit* devem permanecer visualmente desabilitadas no ticket com tooltip explicativo (*"Disponível em versões futuras com AMM/Orderbook descentralizado"*), impedindo que o usuário clique em botões que não enviem ordens válidas ao backend.

---

## 6. Handoff e Próximos Passos (Sprint 27)

- **Sprint 27 — Trading Shell UI (Feature-Flagged):**
  - Implementar guard de rota `/trading` com base em `FEATURE_FOREX_SHELL`.
  - Construir layout desktop responsivo com visual Glassmorphism e tema Aethom/DAI Chain.
  - Integrar Watchlist de pares reais do `MarketRepository` e gráfico de velas com badge visível de laboratório.
- **Sprint 28 — Order Ticket Mapeado:**
  - Ticket de ordem simplificado: abas "Comprar" e "Vender", executando as ações canônicas `buy` e `sell` da Fase E.
  - Seletor de ordens com "A Mercado (Market)" ativo e tipos avançados desabilitados com justificativa transparente.

# Sprint 20 — Market widgets (price + candles mock)

> **Status:** Concluído  
> **Data:** 26/10/2026  
> **Objetivo:** D04 honestos — transparência total de mercado sem AMM/DEX descentralizado em produção; ticker + sparkline e gráfico candlestick com badge obrigatório **Lab / Mock**.

---

## 1. Resumo Executivo & Decisão de Produto (D04)

Na arquitetura atual da DAI Chain, os endpoints de marketplace (`/marketplace/price`, `/marketplace/candles`, `/marketplace/trades`) do Orquestrador e do Dyson Marketplace Service geram séries temporais e simulações para validação de layout e fluxos de negociação antes do lançamento oficial de pools de liquidez on-chain.

**Diretriz D04 (Transparência Honest Market):**
- O frontend da DAI Chain **nunca omite o aviso de mock/simulação**.
- Foi introduzido o componente padronizado [`LabMockBadge`](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/frontend/lib/ui/components/lab_mock_badge.dart), que acompanha tooltips informativos e destaque visual (estilo âmbar/ouro transparente com ícone de balão de ensaio `science_rounded`).
- Toda e qualquer tela e widget de cotações exibe de forma explícita que os preços e gráficos são gerados em ambiente laboratorial/sandbox para testes de liquidez.

---

## 2. Componentes Criados & Arquitetura

### 2.1 Modelo de Domínio: `MarketCandle`
Arquivo: [`lib/domain/market/market_candle.dart`](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/frontend/lib/domain/market/market_candle.dart)
- Suporta parsing flexível de payloads JSON (tanto campos por extenso `open`, `close`, `high`, `low`, `volume`, `timestamp` quanto compactos `o`, `c`, `h`, `l`, `v`, `t`).
- Métodos auxiliares: `isBullish`, `formattedTime`, `formattedDate`.
- Gerador determinístico de velas de fallback (`MarketCandle.mockCandles({int count = 24, double initialPrice = 1.05})`), garantindo renderização rica de gráficos mesmo quando a API estiver em manutenção.

### 2.2 Gráfico de Velas Japonesas: `CandlestickChart`
Arquivo: [`lib/features/market/widgets/candlestick_chart.dart`](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/frontend/lib/features/market/widgets/candlestick_chart.dart)
- Implementado via Flutter `CustomPainter` de alta performance (60 FPS contínuos, zero dependências externas pesadas).
- Apresenta:
  - Velas de alta (verde neon `DaiChainColors.success`) e velas de baixa (vermelho neon `DaiChainColors.danger`).
  - Pavios/sombras superior e inferior proporcionais a `high` e `low`.
  - Barras de volume no rodapé com opacidade calibrada.
  - Médias móveis com curvas suavizadas: MA(5) em ciano e MA(10) em ouro.
  - Escala de preços à direita e linhas de grade pontilhadas sutis.

### 2.3 Micro-gráficos: `SparklineChart`
Arquivo: [`lib/features/market/widgets/sparkline_chart.dart`](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/frontend/lib/features/market/widgets/sparkline_chart.dart)
- Renderização ultraleve de tendência de preço com gradiente sob a curva para os cards do dashboard e listas compactas.

### 2.4 Badge de Transparência: `LabMockBadge`
Arquivo: [`lib/ui/components/lab_mock_badge.dart`](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/frontend/lib/ui/components/lab_mock_badge.dart)
- Badge em formato pill com animação/estilo glassmórfico.
- Tooltip explicativo: *"Dados de teste/lab gerados por simulação de mercado. Não reflete liquidez descentralizada de produção."*
- Permite variantes compacta (`isCompact: true`) e padrão.

### 2.5 Página Completa de Trade: `TradePage`
Arquivo: [`lib/features/trade/trade_page.dart`](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/frontend/lib/features/trade/trade_page.dart)
- Substitui a página de stub anterior na rota `/trade`.
- Card Hero com preço do par DTC/USD, variação 24h, volume e badge obrigatório de mock.
- Seletor de timeframes dinâmico: `15m`, `1h`, `4h`, `1d`.
- Painel de simulação de ordens de Compra e Venda com feedback visual transparente (Snackbars informando a execução em sandbox).

### 2.6 Integração no Dashboard
Arquivo: [`lib/features/dashboard/modules/market_ticker_module.dart`](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/frontend/lib/features/dashboard/modules/market_ticker_module.dart)
- Inclusão do `LabMockBadge(isCompact: true)` no cabeçalho do módulo.
- Mini-sparklines em cada par listado (DTC/USD, ETH/USD, DAI/USD, SOL/USD).

---

## 3. Cobertura de Testes (TDD & Regressão)

Testes desenvolvidos e executados:
1. `test/domain/market/market_candle_test.dart` (4 testes):
   - Parsing JSON padrão (`open`, `close`, etc.).
   - Parsing JSON compacto (`o`, `c`, `h`, `l`, etc.).
   - Identificação de candles bullish e bearish.
   - Geração de lista mock determinística.
2. `test/ui/components/lab_mock_badge_test.dart` (3 testes):
   - Renderização correta do texto "LAB / MOCK".
   - Exibição de tooltip explicativo sobre ausência de AMM em produção.
   - Renderização no modo compacto.
3. `test/features/market/candlestick_chart_test.dart` (3 testes):
   - Renderização do `CandlestickChart` com velas e médias móveis.
   - Estado vazio amigável quando sem velas.
   - Renderização em timeframes diversos.
4. `test/features/trade/trade_page_test.dart` (3 testes):
   - Presença obrigatória do `LabMockBadge` em todos os estados de tela (**AC Sprint 20**).
   - Alternância de timeframes (15m, 1h, 4h, 1d) e atualização do repositório.
   - Submissão de ordens simuladas de compra/venda na sandbox.
5. Suíte completa de regressão: **200/200 testes aprovados (100% de sucesso)**.
6. Análise estática: `flutter analyze` sem nenhum alerta ou erro.

---

## 4. Critérios de Aceitação (AC)

- [x] **D04 honestos:** Badge `LAB / MOCK` visível e destacado no módulo de mercado e na tela de Trade.
- [x] **Nunca omitir aviso mock:** Banner/badge presente permanentemente em todo componente de mercado.
- [x] **Ticker + Sparkline/Candles:** Gráficos leves com `CustomPainter` implementados e testados.
- [x] **DTO Parse & TDD:** Parsing testado e validado.
- [x] **Build Web Release:** Compilação de produção para Flutter Web concluída com sucesso.

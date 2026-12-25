# Sprint 21 — Markets hub + catalog

> **Status:** Concluído  
> **Data:** 26/10/2026  
> **Objetivo:** T01/T02 — Hub de Mercados, Catálogo de Ativos com busca, filtros por categoria, ordenação e navegação rápida para Buy/Sell.

---

## 1. Resumo Executivo & Escopo (T01/T02)

O **Sprint 21** estabeleceu o **Markets Hub & Catalog** oficial da DAI Chain, unificando a descoberta de instrumentos de negociação (pares DTC, L1/DeFi e Stablecoins) com busca dinâmica em tempo real e atalhos diretos para operações de Compra e Venda.

### 1.1 Entregas Chave
1. **Mercados da DAI Chain:** Catálogo com pares `DTC/USD`, `DTC/BRL`, `ETH/DTC`, `SOL/DTC`, `BTC/DTC`, `DAI/USD` e `USDT/USD`.
2. **Barra de Busca (`market_search_input`):** Filtro em tempo real por par (ex: `DTC`, `ETH`), símbolo base/quote e nome descritivo do ativo (ex: `Real`, `Bitcoin`, `Stablecoin`).
3. **Filtros por Categoria:** Chips para alternância rápida entre `Todos`, `Pares DTC`, `DeFi & L1` e `Stablecoins`.
4. **Ordenação:** Opções por `Volume 24h`, `Variação 24h %`, `Preço` e `Nome`.
5. **Navegação Buy/Sell (Critério de Aceitação):**
   - Botão **Comprar** em cada linha navega para `/trade/buy?pair={pair}` (ou ativa modo de compra).
   - Botão **Vender** navega para `/trade/sell?pair={pair}` (ou ativa modo de venda).
   - Botão **Gráfico** ou clique na linha seleciona o par e abre a visão técnica de velas candlesticks.
6. **Honestidade D04 Permanente:** O `LabMockBadge` permanece visível em todos os módulos e abas.

---

## 2. Componentes Criados & Modificados

### 2.1 Repositório e Estado: `MarketRepository`
Arquivo: [`lib/data/repositories/market_repository.dart`](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/frontend/lib/data/repositories/market_repository.dart)
- Introdução dos enums `MarketCategory` (`all`, `dtc`, `l1Defi`, `stablecoin`) e `MarketSortOption` (`volume`, `change24h`, `priceDesc`, `name`).
- Enriquecimento de `MarketTickerItem` com `name`, `category`, `volume24h`, `displayName` e `formattedVolume`.
- `MarketState`:
  - Propriedades de filtro: `searchQuery`, `selectedCategory`, `selectedSort`, `selectedPair`.
  - Getter computado `filteredItems` que aplica busca textual case-insensitive, filtro categorial e ordenação customizada.
- `MarketNotifier`: métodos `setSearchQuery()`, `setCategory()`, `setSort()`, `selectPair()`.

### 2.2 Tabela e Catálogo de Mercados: `MarketCatalogTable`
Arquivo: [`lib/features/market/widgets/market_catalog_table.dart`](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/frontend/lib/features/market/widgets/market_catalog_table.dart)
- Renderização moderna em glassmorphism.
- Suporte responsivo (Desktop em linha expandida, Mobile em cards compactos empilhados).
- Exibição de:
  - Avatar do ativo com sigla colorida de acordo com a categoria.
  - Símbolo e Nome.
  - Cotação formatada e variação 24h com setas direcionais coloridas.
  - Volume 24h.
  - Gráficos Sparkline 24h embutidos.
  - Ações rápidas: botões de **Comprar**, **Vender** e **Gráfico**.
  - Estado vazio (`market_catalog_empty_state`) com botão de reset de filtros.

### 2.3 Roteamento & Hub de Negociação: `TradePage`
Arquivos:
- [`lib/features/trade/trade_page.dart`](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/frontend/lib/features/trade/trade_page.dart)
- [`lib/app/router.dart`](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/frontend/lib/app/router.dart)
- Suporte a rotas com query params:
  - `/trade?pair=ETH/DTC&tab=catalog`
  - `/trade/buy?pair=DTC/USD`
  - `/trade/sell?pair=DTC/USD`
- Alternador de abas no cabeçalho: `Gráfico & Terminal` e `Hub & Catálogo de Mercados`.
- Destaque automático do modo de operação quando acionado via atalhos de compra/venda.

---

## 3. Cobertura de Testes (TDD)

Foram executados e aprovados **208 testes** com 100% de sucesso:
1. `test/data/repositories/market_repository_test.dart` (5 testes):
   - Obtenção e cálculo de cotações derivadas e catálogo completo.
   - Fallback resiliente em caso de falha da API.
   - `MarketState.filteredItems`: busca textual, filtro de categoria e ordenações.
   - `MarketNotifier`: persistência de filtros e conformidade D04 (`isMock: true`).
2. `test/features/market/market_catalog_table_test.dart` (4 testes):
   - Renderização da tabela, chips e sparklines.
   - Filtragem interativa por categorias.
   - Busca textual e estado vazio amigável com botão de limpeza.
   - Disparo dos callbacks de `onBuy`, `onSell` e `onSelectMarket`.
3. `test/features/trade/trade_page_test.dart` (6 testes):
   - Exibição de cabeçalho, Hero e badge obrigatório de mock.
   - Seleção de timeframes (15m, 1h, 4h, 1d).
   - Ordens simuladas de compra e venda no lab.
   - Alternância entre abas de catálogo e gráfico.
   - Busca no catálogo e navegação para Buy/Sell (**AC Sprint 21**).
   - Abertura com `initialAction=sell` e `initialAction=buy`.
4. Suíte completa de regressão: **208/208 testes aprovados**.
5. Análise estática: `flutter analyze` com **0 problemas**.

---

## 4. Critérios de Aceitação (AC)

- [x] **T01/T02:** Lista mercados DTC, L1/DeFi e Stablecoins com suporte a busca.
- [x] **Search Filter:** Busca case-insensitive por ticker, símbolo e nome.
- [x] **Navegação para Buy/Sell:** Rotas `/trade/buy` e `/trade/sell`, botões de ação rápida e callbacks integrados.
- [x] **D04:** Badge de simulação e transparência mantido visível em todos os estados.

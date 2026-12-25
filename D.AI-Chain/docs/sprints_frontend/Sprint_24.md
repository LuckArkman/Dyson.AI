# Sprint 24 — Trade history + detail

> **Status:** Concluído  
> **Data:** 26/10/2026  
> **Objetivo:** T06 — Histórico de negociações executadas no Marketplace (`GET /Marketplace/trades`) com filtros dinâmicos (Todos, Compras, Vendas, busca textual) e modal detalhado exibindo metadados e notas da carteira.

---

## 1. Resumo Executivo & Escopo (T06)

O **Sprint 24** entregou o módulo completo de **Histórico de Trades e Detalhes de Negociação (Trade History + Detail)** da DAI Chain:
1. **Consumo de Negociações Reais do Marketplace:** Integração do endpoint `GET /Marketplace/trades` do Orquestrador, com parser resiliente e fallback determinístico para o modo laboratório.
2. **Análise das Notas da Carteira:** Identificação e tratamento do comportamento do backend em que as operações do Marketplace são registradas no serviço de carteira com o campo `notes` (ex.: `"Marketplace Buy"` ou `"Marketplace Sell"`), expondo explicitamente essas notas para o usuário tanto na tabela quanto no modal de detalhes.
3. **Filtros por Tipo de Ordem:** Chips interativos para alternar instantaneamente entre **Todos**, **Compras** (verde esmeralda) e **Vendas** (âmbar/laranja).
4. **Busca Textual em Tempo Real:** Campo de busca reativo que filtra por ID do trade, notas da carteira, par de negociação, montante ou preço unitário.
5. **Modal de Detalhes Completo (`TradeDetailModal`):** Diálogo com todos os metadados da transação: ID único, par, tipo de operação, quantidade em DTC, preço unitário, total liquidado em USD, timestamp formatado, notas originais da carteira, hash de transação na DAI Chain com botão de cópia com um clique e selo de honestidade laboratorial.
6. **Interface Responsiva com Alternância Automática:** Tabela rica com cabeçalhos e alinhamentos monetários em desktop (largura >= 900px) e visualização em cards modernos em telas móveis e tablets.
7. **Integração no Hub de Negociação (`TradePage`):** Nova aba *"Histórico de Trades"* adicionada à navegação superior do terminal (`/trade`), além da rota canônica direta `/trade/history`.
8. **Critério de Aceitação de Honestidade (AC D04):** O componente `LabMockBadge` está presente na tabela de histórico e dentro do diálogo de detalhes.

---

## 2. Análise Técnica: Contratos da API & Notas da Carteira

### 2.1 Endpoint de Histórico de Trades
No backend Orquestrador C# ([`Orquestrador/Controllers/MarketplaceController.cs`](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/Orquestrador/Controllers/MarketplaceController.cs#L65-L76)):
- **`GET /Marketplace/trades`**: Retorna as últimas 20 negociações globais registradas no Marketplace:
  ```csharp
  [HttpGet("trades")]
  public async Task<IActionResult> GetRecentTrades()
  {
      var trades = await _walletService.GetRecentGlobalTradesAsync(20);
      return Ok(trades.Select(t => new {
          id = t.id,
          type = t.notes == "Marketplace Buy" ? "buy" : "sell",
          amount = t.amount,
          price = t.price,
          time = t.timestamp,
          notes = t.notes
      }));
  }
  ```

### 2.2 Análise das Notas da Carteira
As negociações do Marketplace misturam notas da carteira (`t.notes`), onde `"Marketplace Buy"` ou anotações customizadas indicam o contexto de execução. O frontend foi modelado para:
- Capturar `notes` de forma flexível;
- Exibir a nota na coluna *"Notas da Carteira"* da tabela e no campo dedicado no modal de detalhes;
- Permitir busca textual direta por essas anotações (ex.: buscando por `"Marketplace Buy"` ou termos da nota).

---

## 3. Arquitetura & Componentes Criados

### 3.1 Modelo de Domínio: `MarketplaceTrade` & `TradeFilterType`
Arquivo: [`lib/domain/trade/trade_models.dart`](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/frontend/lib/domain/trade/trade_models.dart)
- `TradeFilterType`: enum com valores `all`, `buy`, `sell`.
- `MarketplaceTrade`: modelo com propriedades `id`, `type`, `amount`, `price`, `time`, `pair`, `notes`, `txHash`, `walletAddress`.
- Formatadores e getters utilitários:
  - `bool get isBuy => type.toLowerCase() == 'buy';`
  - `bool get isSell => type.toLowerCase() == 'sell';`
  - `double get total => amount * price;`
  - `String get formattedAmount => '${amount.toStringAsFixed(2)} DTC';`
  - `String get formattedPrice => '\$ ${price.toStringAsFixed(decimals)}';`
  - `String get formattedTotal => '\$ ${total.toStringAsFixed(2)}';`
  - `String get formattedTime => 'dd/MM/yyyy HH:mm:ss';`
  - `String get shortId => ...;`
  - `static List<MarketplaceTrade> mockTrades()`: gerador determinístico para fallback laboratorial.

### 3.2 Cliente de Rede: `OrquestradorApi`
Arquivo: [`lib/data/network/orquestrador_api.dart`](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/frontend/lib/data/network/orquestrador_api.dart)
- Método `Future<List<dynamic>> getMarketplaceTrades()`:
  - Invoca `GET /api/Marketplace/trades` (com fallback para `/Marketplace/trades`).
  - Suporta listas JSON ou envelopes `{ "trades": [...] }`.

### 3.3 Repositório e Gerenciamento de Estado: `TradeRepository`
Arquivo: [`lib/data/repositories/trade_repository.dart`](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/frontend/lib/data/repositories/trade_repository.dart)
- `fetchTrades()`: busca dados da API e, em caso de indisponibilidade de rede, aciona `MarketplaceTrade.mockTrades()`.
- `TradeHistoryState`: estado imutável contendo lista de trades, filtro ativo, query de busca, trade selecionado e lista computada `filteredTrades` (ordenada do mais recente ao mais antigo).
- `TradeHistoryNotifier`: StateNotifier com métodos:
  - `refresh()` / `fetchTrades()`: recarrega trades do nó.
  - `setFilter(TradeFilterType filter)`: alterna tipo de ordem.
  - `setSearchQuery(String query)`: aplica filtro textual.
  - `selectTrade(MarketplaceTrade? trade)`: abre/fecha modal de detalhes.
- `tradeHistoryStateProvider`: StateNotifierProvider global.

### 3.4 Modal de Detalhes: `TradeDetailModal`
Arquivo: [`lib/features/trade/widgets/trade_detail_modal.dart`](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/frontend/lib/features/trade/widgets/trade_detail_modal.dart)
- Diálogo Glassmorphism com rolagem protegida contra overflow.
- Badge colorido de Compra/Venda e selo `LabMockBadge`.
- Linhas discriminadas: ID da Operação, Par de Mercado, Quantidade, Preço Unitário, Total Liquidado (USD), Data & Horário, Notas da Carteira e Hash da Transação na DAI Chain (com botão de cópia).
- Botão inferior para fechar o diálogo.

### 3.5 Tabela & Cards Responsivos: `TradeHistoryTable`
Arquivo: [`lib/features/trade/widgets/trade_history_table.dart`](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/frontend/lib/features/trade/widgets/trade_history_table.dart)
- Barra de cabeçalho com título, timestamp de atualização e botão de recarga manual.
- Barra de filtros com chips (Todos, Compras, Vendas) e campo de busca textual com limpeza rápida.
- Estados de UI:
  - **Carregamento:** Indicador circular com tema dourado (`trade_history_loading_indicator`).
  - **Erro:** Card com alerta vermelho, detalhe do erro e botão *Tentar Novamente* (`trade_history_error_view`).
  - **Vazio:** Ícone descritivo, mensagem e botão *Limpar Filtros* (`trade_history_empty_state`).
  - **Desktop:** Tabela de 7 colunas com larguras fixadas para evitar overflow e suporte a scroll horizontal quando a largura for restrita.
  - **Mobile:** Lista de cards verticais com identificador, montante, total, preço, notas e botão *"Ver Detalhes"*.

### 3.6 Integração na `TradePage` e Roteamento
- [`lib/features/trade/trade_page.dart`](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/frontend/lib/features/trade/trade_page.dart):
  - Adição do 3º botão de aba `trade_tab_history` (*"Histórico de Trades"*) ao lado de Gráfico & Terminal e Catálogo.
  - Renderização condicional de `TradeHistoryTable` quando a aba estiver selecionada.
  - Suporte ao parâmetro `initialTab: 'history'`.
- [`lib/app/router.dart`](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/frontend/lib/app/router.dart):
  - Rota dedicada `/trade/history` configurada para abrir a `TradePage(initialTab: 'history')`.

---

## 4. Testes Automatizados (TDD) & Validação de Qualidade

### 4.1 Testes Unitários de Repositório e Notifier
Arquivo: [`test/data/repositories/trade_repository_test.dart`](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/frontend/test/data/repositories/trade_repository_test.dart)
- `MarketplaceTrade parseia JSON e calcula campos formatados corretamente`: Validação de parsing de JSON de trade, tags de compra/venda, formatação de montante, preço, total e IDs.
- `fetchTrades obtém trades de GET /Marketplace/trades com sucesso`: Mock HTTP de resposta com lista de trades.
- `fetchTrades realiza fallback seguro para mockTrades determinísticos em caso de falha`: Simulação de erro 500 garantindo retorno de lista mock sem lançar exceções não tratadas.
- `TradeHistoryNotifier gerencia busca, filtros de tipo e atualização de estado`: Validação de alternância entre filtros (`buy`, `sell`, `all`), busca textual parcial e limpeza de filtro.

### 4.2 Testes de Widgets da Tabela e Modal
Arquivo: [`test/features/trade/trade_history_table_test.dart`](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/frontend/test/features/trade/trade_history_table_test.dart)
- `Renderiza tabela de histórico com título, filtros, LabMockBadge e trades (AC D04 & T06)`: Verifica presença do título, badge de mock, chips de filtro, campo de busca e linhas de trades.
- `Filtros de Buy e Sell alteram itens exibidos`: Testa alternância de chips e assertividade das linhas filtradas.
- `Busca textual filtra trades por query e exibe empty state se não houver match`: Digitação de termos, validação de itens filtrados, estado vazio e botão de reset.
- `Exibe estado de erro com mensagem e botão de retry`: Verificação do card de erro e botão de tentar novamente.
- `Exibe estado de carregamento quando isLoading for true`: Verificação do indicador de progresso.
- `Clicar em Ver Detalhes abre TradeDetailModal com notas da carteira`: Abertura do diálogo, validação dos campos, confirmação da exibição da nota da carteira e fechamento pelo botão.
- `Modo Mobile renderiza cards responsivos`: Simulação de viewport móvel (400x800) e checagem de cards.
- `TradePage com initialTab history exibe TradeHistoryTable diretamente`: Teste de integração da página principal de trade na aba de histórico.

### 4.3 Resultados dos Testes & Análise Estática
- **`flutter analyze`:** `No issues found!` (0 alertas, 0 erros de lint).
- **`flutter test`:** **247/247 testes aprovados (100% de sucesso)** em toda a suíte do frontend.
- **`flutter build web --release`:** Build concluído com sucesso (`✓ Built build/web`).

---

## 5. Próximos Passos & Dependências

Com a conclusão do **Sprint 24**, o módulo de negociação (Trade / Marketplace) dispõe de:
- Catálogo e Hub de Mercados (Sprint 21 • T01/T02);
- Fluxo de Compra completo (Sprint 22 • T03/T05);
- Fluxo de Venda completo (Sprint 23 • T04);
- Histórico e Detalhes de Trades (Sprint 24 • T06).

A base está pronta para os próximos sprints da fase de Negociação & Portfólio.

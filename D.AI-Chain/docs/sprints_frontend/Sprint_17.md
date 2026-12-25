# Sprint 17 — Dashboard Home Modular

## 1. Objetivo & Visão Geral
Modularização da página inicial (`DashboardPage` • D01) com suporte a widgets plugáveis, desacoplamento por meio da interface `DashboardModule`, layout responsivo desktop (2 colunas) vs mobile (stack vertical) e integração completa com os providers de estado da carteira, histórico e cotações de mercado.

---

## 2. Escopo Entregue

1. **Interface `DashboardModule`**:
   - Contrato unificado com identificador único (`id`), título (`title`), prioridade (`priority`), coluna preferencial (`preferredColumn`) e método `build(context, ref)`.
   - Enum `DashboardColumn` (`main` e `side`).
   - Registro desacoplado via provider Riverpod `dashboardModulesProvider`.

2. **Módulo Hero de Saldo Consolidado (`BalanceHeroModule`)**:
   - Exibe o saldo total disponível calculado de forma determinística via `AmountCents`.
   - Estimativa cambial em BRL e USD com base nas cotações de mercado.
   - Alternância de privacidade (`balanceVisibilityProvider`) para ofuscação com `••••••••`.
   - Badge de rede ativa `0xAE7 (DAI CHAIN)` e endereço público truncado com cópia direta para a área de transferência.
   - Botão de recarregamento suave sincronizado com `portfolioStateProvider` e `marketStateProvider`.

3. **Módulo de Ações Rápidas (`QuickActionsModule`)**:
   - 4 botões de ação com ícones e microanimações:
     - **Enviar** (`/wallet/send`)
     - **Receber** (`/wallet/receive`)
     - **Cobranças** (`/wallet/payments`)
     - **Histórico** (`/wallet/history`)
   - Layout com `Expanded` garantindo distribuição simétrica em qualquer resolução sem overflow.

4. **Módulo de Transações Recentes (`RecentTxModule`)**:
   - Apresenta até 4 transações mais recentes da carteira ativa.
   - Empty state amigável para carteiras sem movimentações.
   - Ícones direcionais com cores semânticas (verde para recebimento, dourado para envio).
   - Chip de status integrado via `StatusChip`.
   - Link direto "Ver todas" para a página de histórico completo.

5. **Módulo de Mercado e Métricas de Rede (`MarketTickerModule`)**:
   - `MarketRepository` e `MarketNotifier` com consulta ao endpoint `GET /Marketplace/price` do Orquestrador e fallback resiliente.
   - Listagem dos pares principais: `DTC/BRL`, `DTC/USD`, `DAI/USD`, `ETH/DTC`.
   - Card de status operacional da rede DAI Chain com nó de consenso Akka.NET, finalidade de ~1.2s e métricas de bloco.

6. **Layout Responsivo**:
   - **Desktop (>= 900px)**: 2 colunas lado a lado (Coluna Principal 60% e Coluna Lateral 40%).
   - **Mobile (< 900px)**: Stack vertical linear ordenado por prioridade.
   - Tratamento minucioso de largura com `Wrap`, `Flexible`, `Expanded` e `TextOverflow.ellipsis`, eliminando qualquer risco de `RenderFlex overflow`.

---

## 3. Cobertura de Testes (TDD)

| Suíte de Testes | Cenários Validados | Status |
| :--- | :--- | :--- |
| `market_repository_test.dart` | Parse da resposta do Orquestrador, cálculo de pares derivados, fallback local em falha de rede e atualização de estado via `MarketNotifier`. | **3/3 PASS** |
| `dashboard_modules_test.dart` | Renderização isolada com dados fake de cada módulo: `BalanceHeroModule` (saldo, fiat, toggle privacidade, endereço), `QuickActionsModule` (4 ações), `RecentTxModule` (empty state e lista com `StatusChip`), `MarketTickerModule` (pares e métricas de rede). | **5/5 PASS** |
| `dashboard_page_test.dart` | Layout Desktop 2 colunas (>=900px), layout Mobile stack vertical (<900px), injeção dinâmica de módulos customizados via `dashboardModulesProvider`. | **3/3 PASS** |
| **Suite Completa do Projeto** | Todos os 155 testes automatizados do frontend passaram com 100% de sucesso. | **155/155 PASS** |

---

## 4. Documentação Gerada
- [DASHBOARD_WIDGETS_INVENTORY.md](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/docs/DASHBOARD_WIDGETS_INVENTORY.md): Catálogo completo de widgets, especificação da interface `DashboardModule` e guia para novos módulos.

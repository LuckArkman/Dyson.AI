# Inventário de Widgets e Módulos do Dashboard (Sprint 17 • D01)

Este documento cataloga a arquitetura modular da tela inicial (`DashboardPage`) da aplicação Flutter Web da DAI Chain, descrevendo a interface `DashboardModule`, os módulos padrão implementados, os contratos de layout responsivo e as instruções para criação de novos widgets plugáveis.

---

## 1. Arquitetura Modular (`DashboardModule`)

A interface [DashboardModule](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/frontend/lib/features/dashboard/dashboard_module.dart) estabelece o contrato para qualquer widget ou painel incorporado ao Dashboard:

```dart
enum DashboardColumn {
  /// Coluna principal (60% no desktop, renderizada primeiro no mobile)
  main,

  /// Coluna lateral (40% no desktop, renderizada após a coluna principal no mobile)
  side,
}

abstract class DashboardModule {
  /// Identificador único estável do módulo (ex: 'balance_hero', 'market_ticker').
  String get id;

  /// Título legível do módulo para auditoria e acessibilidade.
  String get title;

  /// Prioridade de ordenação vertical (menor valor = topo).
  int get priority;

  /// Coluna preferencial para posicionamento no layout de duas colunas (Desktop).
  DashboardColumn get preferredColumn;

  /// Constrói o widget com acesso ao BuildContext e ao WidgetRef do Riverpod.
  Widget build(BuildContext context, WidgetRef ref);
}
```

O registro de módulos é gerenciado de forma desacoplada via Riverpod Provider:
- Provider: `dashboardModulesProvider` em [dashboard_page.dart](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/frontend/lib/features/dashboard/dashboard_page.dart).
- Extensibilidade: Novos módulos podem ser injetados em tempo de execução ou testes através de `overrideWithValue` ou plugins dinâmicos.

---

## 2. Layout Responsivo & Breakpoints

A página divide a visualização com base na largura da viewport (`LayoutBuilder`):

| Resolução | Breakpoint | Comportamento do Layout |
| :--- | :--- | :--- |
| **Desktop** | `>= 900.0 px` | **2 Colunas**: Coluna Principal (`flex: 6` / 60%) + Coluna Lateral (`flex: 4` / 40%) separadas por gap de 24px. |
| **Mobile / Tablet** | `< 900.0 px` | **1 Coluna (Stack)**: Todos os módulos são empilhados verticalmente ordenados por `priority` asc. |

Ambos os layouts respeitam `ConstrainedBox(maxWidth: 1200)` para preservar a leiturabilidade em monitores ultrawide.

---

## 3. Catálogo de Widgets Implementados

### 3.1. `BalanceHeroModule` (Prioridade: 10 • Coluna: `main`)
- **Arquivo**: [balance_hero_module.dart](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/frontend/lib/features/dashboard/modules/balance_hero_module.dart)
- **Objetivo**: Apresenta o saldo consolidado da carteira em DTC e conversões fiduciárias em tempo real.
- **Recursos Principais**:
  - Badge de rede ativa: `0xAE7 (DAI CHAIN)`.
  - Exibição de endereço público truncado com cópia para clipboard via clique.
  - Alternador de privacidade (`balanceVisibilityProvider`): ofusca os saldos com `••••••••` e `≈ R$ ••••••`.
  - Botão de atualização de saldos (`refresh()`) sincronizado com o `portfolioStateProvider` e `marketStateProvider`.
  - Estimativa monetária convertida em BRL (via cotação do Orquestrador) e USD.

### 3.2. `QuickActionsModule` (Prioridade: 20 • Coluna: `main`)
- **Arquivo**: [quick_actions_module.dart](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/frontend/lib/features/dashboard/modules/quick_actions_module.dart)
- **Objetivo**: Fornece atalhos de um toque para os fluxos operacionais mais frequentes.
- **Ações Disponíveis**:
  1. **Enviar** (`/wallet/send`): Inicia o fluxo de transferência em 2 etapas (W05).
  2. **Receber** (`/wallet/receive`): Exibe o QR Code e chave pública para recebimento (W06).
  3. **Cobranças** (`/wallet/payments`): Gestão de Payment Requests e Payment Keys (W10/W11).
  4. **Histórico** (`/wallet/history`): Navega para o extrato de liquidação on-chain (W08).

### 3.3. `RecentTxModule` (Prioridade: 30 • Coluna: `main`)
- **Arquivo**: [recent_tx_module.dart](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/frontend/lib/features/dashboard/modules/recent_tx_module.dart)
- **Objetivo**: Exibe uma listagem compacta com até as 4 transações mais recentes da carteira.
- **Recursos Principais**:
  - Empty state amigável quando não houver movimentações registradas.
  - Ícone direcional com cores semânticas (verde para entrada, dourado para saída).
  - Chip de status padronizado via `StatusChip` (`settled`, `processing`, `failed`).
  - Endereços truncados e valores com sinal explícito (`+ DTC 150,00` / `- DTC 50,00`).
  - Botão "Ver todas" com redirecionamento direto para `/wallet/history`.

### 3.4. `MarketTickerModule` (Prioridade: 40 • Coluna: `side`)
- **Arquivo**: [market_ticker_module.dart](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/frontend/lib/features/dashboard/modules/market_ticker_module.dart)
- **Objetivo**: Informações de mercado e status operacional da rede descentralizada.
- **Recursos Principais**:
  - Lista de pares cotados: `DTC/BRL`, `DTC/USD`, `DAI/USD`, `ETH/DTC`.
  - Indicadores visuais de variação em 24h (verde para alta, vermelho para baixa).
  - Card integrado de Métricas da Rede DAI (`network_status_summary_card`):
    - Status de saúde: `0xAE7 (DAI CHAIN)`.
    - Motor de consenso: `Galileu Akka.NET`.
    - Tempo de bloco / finalidade: `~1.2s (Finality imediata)`.
    - Bloco atual e TPS em tempo real.

---

## 4. Guia de Criação de Novos Módulos

Para adicionar um novo módulo ao Dashboard:

1. Crie uma classe que implemente `DashboardModule`:
```dart
class MyCustomModule implements DashboardModule {
  const MyCustomModule();

  @override
  String get id => 'my_custom_module';

  @override
  String get title => 'Meu Novo Painel';

  @override
  int get priority => 25; // Define ordem vertical

  @override
  DashboardColumn get preferredColumn => DashboardColumn.side;

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    return GlassPanel(
      padding: const EdgeInsets.all(20),
      child: Text('Conteúdo do painel'),
    );
  }
}
```

2. Registre a instância na lista em `dashboardModulesProvider` dentro de [dashboard_page.dart](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/frontend/lib/features/dashboard/dashboard_page.dart).

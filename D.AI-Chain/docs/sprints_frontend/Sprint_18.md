# Sprint 18 — Network Status & Graph Read-Only

## 1. Objetivo & Visão Geral
Implementação das páginas e componentes de visualização de status da rede e topologia do grafo de nós (D02/D03), integrando-se aos endpoints do `NodeController` do Orquestrador (`/api/node/status`, `/api/node/health` e `/api/node/graph-data`), com suporte a visualização de métricas de saúde, nós e links, JSON do grafo, inspeção de peers gossip e resiliência com empty state caso a API esteja offline (sem crash).

---

## 2. Escopo Entregue

1. **Cliente HTTP & Integração Orquestrador (`OrquestradorApi`)**:
   - `getNodeStatus()`: consulta `GET /node/status`.
   - `getNodeHealth()`: consulta `GET /node/health`.
   - `getNodeGraphData()`: consulta `GET /node/graph-data`.

2. **Modelos de Domínio (`lib/domain/network/`)**:
   - `NodeStatus`: dados do nó local (id, estado operacional, portas P2P/RPC, contagem de peers, altura de bloco, status de sincronização).
   - `NetworkHealth`: métricas vitais de saúde (status geral, uptime formatado, uso de memória em MB, percentual de CPU, latência P2P em ms, total de conexões, timestamp do último bloco e mapa de integridade dos componentes internos: Akka.NET Consensus, P2P Gossip, RPC Server e Storage Engine).
   - `NetworkGraphData`, `NetworkNode`, `NetworkLink`: topologia completa da rede com nós (id, label, tipo [validator, full, relay], status, latência) e links de conectividade P2P (source, target, bandwidth, latency).
   - Suporte a fallback seguro em modo lab para desenvolvimento local caso a API física ainda não esteja inicializada.

3. **Repositório & Estado Riverpod (`NetworkRepository` / `NetworkNotifier`)**:
   - Centralização das chamadas em `NetworkRepository`.
   - Gerenciamento de estado via `networkStateProvider` (`NetworkState`):
     - Cache dos últimos dados coletados.
     - Indicador de carregamento (`isLoading`).
     - Detecção de nó offline (`isOffline`).
     - Controle da aba ativa (`currentTab`: `health`, `graph`, `json`, `peers`).
     - Função `refresh()` com tratamento de exceções garantindo que a UI jamais quebre em falha de conexão.

4. **Interface Visual (`NetworkPage` • `/network`)**:
   - **Header de Governança e Status**:
     - Badges de conectividade (`Online`, `Simulação Lab` ou `Offline`).
     - Altura do bloco e latência média em tempo real.
     - Botão de atualização manual com indicador de carregamento.
   - **Navegação por Abas**:
     - **Métricas de Saúde (D02)**: Grid de métricas de alto impacto (Uptime, Latência, Memória, CPU, Conexões Ativas, Altura do Bloco) e detalhamento dos componentes de infraestrutura.
     - **Topologia & Grafo (D03)**: Resumo da topologia (total de nós, nós ativos, links P2P), listagem visual de nós com chips de função (Validador, Nó Completo, Relay) e mapa de links P2P.
     - **Grafo JSON**: Visualizador de código monoespaçado com formatação JSON estruturada e botão "Copiar JSON" para fácil diagnóstico técnico.
     - **Peers Gossip**: Lista de nós vizinhos conectados via protocolo de gossip com endereço, portas e latência.
   - **Empty State Resiliente (API Down)**:
     - Componente visual elegante em caso de falha de conexão com a API, contendo orientações para inicialização do `NodeController` e botão de nova tentativa, garantindo o Critério de Aceitação de **zero crash**.

5. **Navegação & Roteamento**:
   - Rota `/network` adicionada ao `AppRouter` no `ShellRoute`.
   - Integração na Home (`DashboardPage` / `MarketTickerModule`): Card de métricas de rede com botão direto "Ver Topologia & Grafo da Rede".

---

## 3. Cobertura de Testes (TDD)

| Suíte de Testes | Cenários Validados | Status |
| :--- | :--- | :--- |
| `network_models_test.dart` | Parse de JSON do `NodeStatus`, `NetworkHealth`, `NetworkGraphData`, nós e links; fallback de laboratório seguro. | **5/5 PASS** |
| `network_repository_test.dart` | Consulta com sucesso dos três endpoints da API; ativação de fallback local em erro HTTP; transições do `NetworkNotifier` e alternância de abas. | **5/5 PASS** |
| `network_page_test.dart` | Renderização dos cards de saúde (D02); renderização de nós e links na topologia (D03); visualização do JSON e exibição de empty state offline sem crash. | **3/3 PASS** |
| `dashboard_page_test.dart` | Responsividade Desktop (2 colunas) e Mobile (stack vertical) com o novo botão de navegação para a rede. | **3/3 PASS** |
| **Suite Completa do Projeto** | Todos os testes automatizados do frontend passaram com 100% de sucesso. | **168/168 PASS** |

---

## 4. Critérios de Aceitação Verificados
- [x] **D02 (Cards Health)**: Métricas de uptime, CPU, RAM, latência e blocos presentes e responsivas.
- [x] **D03 (Grafo JSON)**: Visualização estruturada de nós e links + exibição raw JSON com cópia para clipboard.
- [x] **Empty se API Down**: Estado de erro tratado sem exceções não capturadas.
- [x] **Status page sem crash**: Verificado tanto em modo online, lab e offline total via testes de widget.

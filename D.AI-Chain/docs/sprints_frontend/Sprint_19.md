# Sprint 19 — Notificações Locais + Banner de Conexão

## 1. Objetivo & Visão Geral
Implementação da **Central de Notificações Local (D05 - Inbox)** e do **Banner de Conexão e API Down (D06)**, proporcionando uma experiência de mensagens rica, orientada ao usuário e persistente no cliente, combinada com detecção resiliente de desconexão com o nó Orquestrador da DAI Chain ou perda de internet, sem causar crashes na aplicação.

---

## 2. Escopo Entregue

1. **Modelo de Notificações (`lib/domain/notifications/app_notification.dart`)**:
   - Entidade `AppNotification` com suporte a `id`, `title`, `message`, `timestamp`, `type` (`transfer`, `paymentRequest`, `network`, `security`, `general`), `isRead`, `actionUrl` e `metadata`.
   - Serialização e deserialização JSON completas (`toJson` e `fromJson`).
   - Coleção `labNotifications()` para inicialização demonstrativa no ambiente de desenvolvimento.

2. **Armazenamento Local Desacoplado (`lib/core/storage/local_notification_store.dart`)**:
   - Interface `NotificationStorage` com implementação `InMemoryNotificationStorage`.
   - `LocalNotificationStore`: gerenciador de operações CRUD no cliente (adicionar, listar ordenado por data descendente, marcar como lida, marcar todas como lidas, deletar e limpar).
   - Elimina dependência obrigatória de serviços externos de push (FCM / APNs) durante a navegação web.

3. **Repositório & Gerenciamento de Estado Riverpod (`NotificationRepository`)**:
   - `NotificationRepository`: provê métodos de conveniência para geração automática de alertas:
     - `notifyTransferSent(...)`: emissão ao concluir envio de DTC.
     - `notifyTransferReceived(...)`: emissão ao detectar depósito.
     - `notifyPaymentRequest(...)`: emissão na criação ou liquidação de cobrança.
     - `notifyNetworkEvent(...)`: alertas sobre estado operacional do nó e consenso.
   - `NotificationNotifier` e `notificationStateProvider`: gerenciam estado de carregamento, contagem de não lidas e filtros dinâmicos (`all`, `unread`, `transfers`, `payments`, `system`).
   - Provider dedicado `unreadNotificationCountProvider` para badges otimizados.

4. **Monitoramento de Conexão & Banner de API Down (`ConnectionStatusBanner` • D06)**:
   - `ConnectionStatusState` e `ConnectionStatusNotifier` (`lib/data/repositories/connection_status_repository.dart`):
     - Monitora a conectividade com o nó Orquestrador via ping no endpoint `/node/health`.
     - Detecta estados de:
       - **Queda de Internet**: "Sem conexão com a internet. O aplicativo está operando em modo offline."
       - **Nó Offline (API Down)**: "Nó Orquestrador desconectado (API offline). Operando com dados locais e cache da sessão."
     - Ações no banner: botão "Reconectar" com micro-loading de progresso e botão de dispensar aviso (`onDismiss`).
   - Integrado diretamente no `buildBodyWithBanner()` do `AppShell`.

5. **Interface do Usuário (UI) & Navegação**:
   - **`NotificationsPage` (`/notifications`)**:
     - Header responsivo com título estilizado, badge de quantidade de novas notificações e ações de "Marcar lidas" e "Limpar tudo".
     - Barra de chips para filtragem rápida por tipo de notificação.
     - Lista de cartões com ícones temáticos (`DaiChainColors`), indicador de não lida, data relativa ("Agora", "há 5m", etc.), link de navegação direta para detalhes da ação e botão individual de exclusão.
     - Empty state com visual amigável e botão "Gerar Notificação de Teste" para validação imediata em laboratório (**AC da sprint**).
   - **`NotificationBadgeButton`**:
     - Botão com sino integrado ao `AppShell` no `NavigationRail` (Desktop) e no `AppBar` (Mobile), exibindo badge numérico vermelho com contador de não lidas e redirecionamento direto para `/notifications`.
   - Rota `/notifications` registrada no `AppRouter`.

6. **Documentação de Gap Push**:
   - Análise de gap push sem FCM e proposta de arquitetura Web Push descentralizada via Service Worker e VAPID registrada em `docs/GAP_PUSH_NOTIFICATIONS.md`.

---

## 3. Cobertura de Testes (TDD)

| Suíte de Testes | Cenários Validados | Status |
| :--- | :--- | :--- |
| `app_notification_test.dart` | Serialização/deserialização JSON, mapeamento de tipos, `copyWith` e dados de laboratório. | **4/4 PASS** |
| `local_notification_store_test.dart` | Armazenamento inicial, CRUD local (add, markAsRead, markAllAsRead, delete, clearAll) e serialização de lista. | **4/4 PASS** |
| `notification_repository_test.dart` | Disparo tipado de transferências, cobranças e rede; filtragem dinâmica no notifier e transições de leitura. | **2/2 PASS** |
| `connection_status_banner_test.dart` | Exibição correta quando offline ou API down; clique em reconectar com spinner e dismiss do banner. | **4/4 PASS** |
| `notifications_page_test.dart` | Empty state com criação de notificação de teste (AC); filtros por chip, marcação de lida no clique e exclusão individual. | **3/3 PASS** |
| `app_shell_test.dart` | Presença do botão de notificações no Desktop/Mobile e navegação para `/notifications`. | **4/4 PASS** |
| **Suite Completa do Projeto** | Todos os 186 testes automatizados do frontend passaram com 100% de sucesso. | **186/186 PASS** |

---

## 4. Critérios de Aceitação Verificados
- [x] **D05 (Inbox de Notificações)**: Armazenamento local no cliente com ordenação cronológica e filtros.
- [x] **D06 (Banner API Down / Conexão)**: Alerta visível no topo quando o nó Orquestrador ou a internet estão fora do ar.
- [x] **Notificação local aparece no inbox**: Verificado via teste de widget criando e listando notificação no inbox.
- [x] **Documentação de Gap Push**: Registrado detalhadamente em `GAP_PUSH_NOTIFICATIONS.md`.

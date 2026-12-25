# Relatório de Análise: Gap de Push Notifications (Web & Orquestrador)

## 1. Contexto & Diagnóstico
Na **Sprint 19**, implementamos a **Central de Notificações Local (D05)** e o **Banner de Conexão/API Down (D06)** da plataforma Web da DAI Chain.
Durante o levantamento de requisitos, identificou-se a ausência de infraestrutura de **Push Notifications** (como Firebase Cloud Messaging — FCM ou Web Push) tanto no backend (`Orquestrador` em ASP.NET Core) quanto no frontend Web (Flutter Web).

---

## 2. Abordagem Adotada na Sprint 19 (Modo Local / Client-Side)
Para atender à especificação de produto sem bloquear a entrega da experiência de usuário, adotamos a arquitetura **`LocalNotificationStore`**:

1. **Armazenamento no Cliente**:
   - As notificações são geradas e consumidas localmente pela aplicação Web.
   - Eventos como:
     - Transferências enviadas ou recebidas durante a sessão.
     - Criação e liquidação de solicitações de pagamento (`PaymentRequest`).
     - Alertas de consenso, conectividade P2P e quedas do nó Orquestrador.
   - Os dados são mantidos em cache ordenado por data e com persistência local de navegador.

2. **Vantagens Imediatas**:
   - **Zero dependência externa**: não exige chaves de API pagas ou serviços de terceiros como Google Firebase.
   - **Privacidade total**: nenhuma informação de carteira, saldo ou endereço IP é enviada a servidores de analytics ou push gateways externos.
   - **Operação Offline**: a caixa de entrada continua funcional mesmo se o nó estiver desconectado.

---

## 3. O Gap de Push Assíncrono (Quando a Aba está Fechada)
O modelo `LocalNotificationStore` cobre 100% dos eventos que ocorrem enquanto o usuário está com o aplicativo aberto ou minimizado no navegador.
No entanto, **não é possível acordar o navegador em segundo plano** ou exibir notificações no sistema operacional (Windows, macOS, Linux, Android) quando:
1. A aba do navegador foi completamente encerrada.
2. Uma transferência foi recebida na blockchain vinda de um terceiro enquanto o usuário estava offline.
3. Ocorreu um corte em stake ou evento de liquidação na DEX sem que o usuário estivesse com o site aberto.

---

## 4. Arquitetura Alvo Recomendada (Roadmap Futuro)

Para implementar Push Notifications genuínas e descentralizadas no futuro sem violar a soberania do ecossistema DAI Chain:

```
┌─────────────────┐       1. Register SW & VAPID Keys       ┌──────────────────┐
│  Flutter Web    │ ──────────────────────────────────────> │  Browser Push    │
│  Service Worker │ <────────────────────────────────────── │  Service (W3C)   │
└────────┬────────┘            2. Push Subscription         └────────┬─────────┘
         │                                                           ▲
         │ 3. POST /api/notifications/subscribe                      │
         ▼                                                           │
┌─────────────────────────────────┐   4. WebPush (Payload Cripto)   │
│ Orquestrador (ASP.NET Core 8)   │ ─────────────────────────────────┘
│ - NotificationDispatcher        │
│ - Subscriptions Repository      │
│ - EVM Event Listener (Akka.NET) │
└─────────────────────────────────┘
```

### Componentes Necessários:
1. **Frontend (Flutter Web / PWA)**:
   - Registro de um `service-worker.js` nativo na raiz web.
   - Solicitação de permissão de notificação padrão do navegador (`Notification.requestPermission()`).
   - Obtenção da `PushSubscription` padrão da W3C utilizando chaves **VAPID** (Voluntary Application Server Identification).
2. **Backend (`Node.Orquestrador`)**:
   - Endpoint `POST /api/notifications/subscribe`: armazena o endpoint e as chaves públicas `p256dh` e `auth` da subscription do usuário.
   - Serviço em segundo plano (`BackgroundService` ou Akka.NET Actor) ouvindo eventos da EVM/BlockChain (ex.: `Transfer`, `PaymentCompleted`).
   - Biblioteca C# WebPush (ex.: `WebPush-Net` ou `Lib.Net.Http.WebPush`) para despachar mensagens criptografadas RFC 8291 diretamente aos serviços de push dos navegadores (Google Push Service, Mozilla Push, Apple APNs Web Push).

---

## 5. Conclusão
A solução entregue na Sprint 19 provê uma experiência de **Inbox rica, reativa e auditável** para o usuário, ao mesmo tempo em que preserva a arquitetura desacoplada e livre de custos de infraestrutura de terceiros, com caminho claro de evolução documentado neste gap.

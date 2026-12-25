# Sprint 16 — Payment requests & payment keys (W10/W11)

**Fase:** C (P1 - Carteira e Operações Financeiras)  
**Status:** Concluído com Sucesso  
**Data:** 2026-10-26  

---

## 1. Objetivos & Escopo

1. **Objetivo:** Implementar os fluxos W10 (Payment Requests) e W11 (Payment Keys) na aplicação Flutter Web da DAI Chain.
2. **Escopo:**
   - Criação e visualização de solicitações de cobrança com valor, memo, beneficiário e geração de deep link / QR code.
   - Consulta e atualização de status de cobrança (`pending`, `completed`, `cancelled`) e ação de cancelamento pelo beneficiário.
   - Geração de Payment Keys criptográficas de uso único com limites configuráveis.
   - Resolução pública de Payment Keys através de endpoint desprotegido `POST /api/payment-keys/resolve` (`[AllowAnonymous]`) e atalho direto para transferência.
   - Deep link web `/pay/r/:id` com tela dedicada para visualização e pagamento imediato com a carteira conectada.

---

## 2. Artefatos Criados & Atualizados

- **Domínio:**
  - [`lib/domain/payments/payment_request_model.dart`](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/frontend/lib/domain/payments/payment_request_model.dart): Entidades `PaymentRequestModel`, `PaymentKeyModel` e `PaymentKeyResolution` com tratamento decimal preciso e geração de deep links canônicos.
  - [`lib/domain/wallet/transfer_models.dart`](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/frontend/lib/domain/wallet/transfer_models.dart): Extensão do `DaiChainUri.tryParse` para suportar queries `address` ou `to` e `notes` ou `memo`.
- **Infraestrutura & Repositório:**
  - [`lib/data/network/orquestrador_api.dart`](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/frontend/lib/data/network/orquestrador_api.dart): Adição do método `getPaymentKey` e suporte completo aos endpoints `/payment-requests` e `/payment-keys`.
  - [`lib/data/repositories/payment_requests_repository.dart`](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/frontend/lib/data/repositories/payment_requests_repository.dart): Repositório e `PaymentRequestsNotifier` gerenciando estado reativo de cobranças e chaves.
- **Telas & Navegação:**
  - [`lib/features/payments/payment_requests_page.dart`](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/frontend/lib/features/payments/payment_requests_page.dart) (`/wallet/payments`): Página unificada em tabs para W10 (Cobranças) e W11 (Payment Keys).
  - [`lib/features/payments/pay_request_page.dart`](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/frontend/lib/features/payments/pay_request_page.dart) (`/pay/r/:id`): Destino canônico para deep links web com QR code, dados da cobrança e botão de pagamento direto com carteira conectada.
  - [`lib/features/wallet/wallet_page.dart`](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/frontend/lib/features/wallet/wallet_page.dart): Botão de atalho `wallet_payments_button` no card da carteira ativa.
  - [`lib/app/router.dart`](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/frontend/lib/app/router.dart): Registro das rotas e liberação de `/pay/r/:id` como rota pública acessível.
- **Documentação:**
  - [`D.AI-Chain/docs/PAYMENT_REQUESTS_CONTRACTS.md`](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/docs/PAYMENT_REQUESTS_CONTRACTS.md): Especificação dos contratos HTTP e matriz de status.

---

## 3. Matriz de Critérios de Aceite (AC)

| Critério de Aceite | Status | Verificação |
| :--- | :---: | :--- |
| **W10: Criação de Cobrança** | **PASS** | Usuário cria cobrança com valor e memo; QR Code e link `/pay/r/:id` são gerados na hora. |
| **W10: Status & Cancel** | **PASS** | Status reflete `Pendente`; ação de cancelamento atualiza status na API para `Cancelado`. |
| **W11: Criação de Payment Key** | **PASS** | Geração de chave criptográfica de uso único com limites e destino. |
| **W11: Resolução Pública** | **PASS** | Resolução sem token (`AllowAnonymous`) exibindo destino, limites e atalho para envio. |
| **Deep Link `/pay/r/:id`** | **PASS** | Rota pública acessível com dados do beneficiário, valor, status e botão de pagar com carteira. |
| **Suíte de Testes (TDD)** | **PASS** | 16 novos testes implementados; total do projeto: 144 testes com 100% de sucesso. |

---

## 4. Fechamento da Fase C (P1)

Com a conclusão da Sprint 16, a **Fase C (P1)** do roadmap está oficialmente encerrada, totalizando todas as operações críticas de carteira:
- Conexão e criação de carteiras sem vazamento de private keys (Sprint 11).
- Provedor Web3 injetado e assinatura EIP-191 (Sprint 12).
- Consulta de saldos e composição de portfólio (Sprint 13).
- Envio, recebimento e geração de QR code (Sprint 14).
- Histórico denso e detalhe com link para explorer (Sprint 15).
- Cobranças (Payment Requests) e chaves de pagamento (Payment Keys) (Sprint 16).

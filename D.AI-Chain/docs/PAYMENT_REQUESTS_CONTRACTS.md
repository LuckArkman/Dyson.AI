# Contratos de Integração: Payment Requests & Payment Keys (W10/W11)

**Plataforma:** DAI Chain / Aethom  
**Sprint:** 16 — Payment requests & payment keys  
**Versão:** 1.0  
**Data:** 2026-10-26  

---

## 1. Visão Geral

A **Sprint 16** fecha a **Fase C (P1)** da esteira de 40 Sprints da carteira web da DAI Chain, introduzindo dois mecanismos essenciais de liquidação e cobrança descentralizada:
1. **Payment Requests (W10):** Solicitações de pagamento identificadas por ID único, com status em tempo real (`pending`, `completed`, `cancelled`), suporte a deep links no padrão `daichain://pay` e rotas web canônicas `/pay/r/:id`.
2. **Payment Keys (W11):** Chaves descartáveis ou temporárias geradas pelo recebedor para permitir transferências e resoluções públicas (via endpoint desprotegido `[AllowAnonymous]`) sem expor diretamente o endereço público principal da carteira.

---

## 2. Contratos da API (Orquestrador)

### 2.1. Payment Requests (W10)

Todas as chamadas deste módulo exigem cabeçalho de autenticação JWT (`Authorization: Bearer <token>`).

#### `POST /api/payment-requests`
Cria uma nova solicitação de cobrança.

- **Request Body (`CreatePaymentRequestDto`):**
  ```json
  {
    "payeeAddress": "0x71C634C2447934366130ef50c1E21980327f3B29",
    "amount": 250.00,
    "currency": "DTC",
    "memo": "Fatura de Serviço #1024"
  }
  ```
- **Response (200 OK):**
  ```json
  {
    "id": "e4f8b912a7bc438992e59178ad041234",
    "payeeAddress": "0x71C634C2447934366130ef50c1E21980327f3B29",
    "payerAddress": null,
    "amount": 250.00,
    "currency": "DTC",
    "memo": "Fatura de Serviço #1024",
    "status": "pending",
    "createdAt": "2026-10-26T12:00:00Z",
    "updatedAt": null
  }
  ```

#### `GET /api/payment-requests/{id}`
Obtém os detalhes da solicitação de cobrança pelo ID.

- **Response (200 OK):**
  ```json
  {
    "id": "e4f8b912a7bc438992e59178ad041234",
    "payeeAddress": "0x71C634C2447934366130ef50c1E21980327f3B29",
    "amount": 250.00,
    "currency": "DTC",
    "memo": "Fatura de Serviço #1024",
    "status": "pending",
    "createdAt": "2026-10-26T12:00:00Z"
  }
  ```
- **Response (404 Not Found):**
  ```json
  {
    "message": "Payment request não encontrado."
  }
  ```

#### `POST /api/payment-requests/{id}/cancel`
Cancela uma solicitação pendente. Apenas transições de `pending` para `cancelled` são permitidas.

- **Response (200 OK):**
  ```json
  {
    "id": "e4f8b912a7bc438992e59178ad041234",
    "status": "cancelled",
    "updatedAt": "2026-10-26T12:05:00Z"
  }
  ```

#### `GET /api/payment-requests/{id}/status`
Endpoint leve para consulta rápida de status (polling).

- **Response (200 OK):**
  ```json
  {
    "found": true,
    "id": "e4f8b912a7bc438992e59178ad041234",
    "status": "pending",
    "amount": 250.00,
    "currency": "DTC"
  }
  ```

---

### 2.2. Payment Keys (W11)

#### `POST /api/payment-keys` `[Authorize]`
Gera uma chave aleatória criptograficamente segura (`RandomNumberGenerator` de 24 bytes em hex).

- **Request Body (`CreatePaymentKeyDto`):**
  ```json
  {
    "label": "Cobrança Fornecedor Y",
    "destinationAddress": "0x71C634C2447934366130ef50c1E21980327f3B29",
    "maxAmount": 500.00
  }
  ```
  *Nota:* Se `destinationAddress` for omitido, o Orquestrador utiliza o endereço público vinculado à conta do usuário autenticado no JWT.
- **Response (200 OK):**
  ```json
  {
    "id": "9012cdab45ef6789...",
    "key": "3f4a8b2c1d9e0f1a2b3c4d5e",
    "label": "Cobrança Fornecedor Y",
    "destinationAddress": "0x71C634C2447934366130ef50c1E21980327f3B29",
    "maxAmount": 500.00,
    "createdAt": "2026-10-26T12:00:00Z"
  }
  ```

#### `POST /api/payment-keys/resolve` `[AllowAnonymous]`
Permite a qualquer cliente/pagador resolver o endereço de destino e os limites da chave sem requerer autenticação ou expor o histórico prévio da carteira.

- **Request Body (`ResolvePaymentKeyRequest`):**
  ```json
  {
    "key": "3f4a8b2c1d9e0f1a2b3c4d5e"
  }
  ```
- **Response (200 OK):**
  ```json
  {
    "id": "9012cdab45ef6789...",
    "destinationAddress": "0x71C634C2447934366130ef50c1E21980327f3B29",
    "maxAmount": 500.00,
    "redeemed": true,
    "redeemedAt": "2026-10-26T12:15:00Z",
    "label": "Cobrança Fornecedor Y"
  }
  ```

---

## 3. Matriz de Estados de Cobrança

| Status da API | Label na UI | Cor Semântica | Ações Permitidas |
| :--- | :--- | :--- | :--- |
| `pending` | **Pendente** | `warning` (Âmbar) | Pagar com Carteira, Compartilhar Link, Cancelar (beneficiário) |
| `completed` | **Concluído** | `success` (Verde) | Visualizar Recibo, Consultar Explorer |
| `cancelled` | **Cancelado** | `danger` (Vermelho) | Reabrir criação, Visualizar histórico |

---

## 4. Deep Links e Rotas Web

- **Deep Link Canônico de URI:**
  `daichain://pay?id=<id>&amount=<amount>&to=<payeeAddress>&memo=<memo>`
- **Deep Link Web:**
  `https://app.daichain.dyson.ai/#/pay/r/<id>`
- **Navegação Web Interna:**
  - `/wallet/payments`: Gestão completa de cobranças e chaves (tabs W10 e W11).
  - `/pay/r/:id`: Tela pública de destino para pagamento da cobrança via QR Code ou transferência EVM direta.

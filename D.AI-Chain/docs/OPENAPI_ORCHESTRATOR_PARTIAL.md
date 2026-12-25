# Especificação de Contratos OpenAPI (Parcial) — Orquestrador .NET

**Serviço:** Orquestrador API  
**Host Padrão:** `http://localhost:5001/api`  
**Cliente Consumidor:** `daichain_web` (`OrquestradorApi`)  
**Data:** 2026-10-26  

---

## 1. Regra Global de Segurança no Front-end

> ⚠️ **Invariante Crítica:** Toda resposta JSON processada pelo cliente `OrquestradorApi` passa obrigatoriamente pelo método estático `stripPrivateKeys()`. Qualquer campo nomeado `privateKey`, `PrivateKey`, `private_key`, `seed`, `mnemonic` ou `secret` é sumariamente expurgado de qualquer nível de profundidade (objeto ou array) antes de ser entregue aos blocos de estado ou de apresentação.

---

## 2. Endpoints do Módulo Session

### `POST /Session/register`
- **Descrição:** Registra um novo usuário no ecossistema e vincula endereço de carteira opcional.
- **Autenticação:** Nenhuma.
- **Request Body:**
  ```json
  {
    "name": "string",
    "email": "string",
    "password": "string",
    "walletAddress": "string?"
  }
  ```
- **Responses:**
  - `200 OK`: `{"id": "string", "name": "string", "email": "string", "walletAddress": "string"}`
  - `400 Bad Request`: `{"error": "string"}`

### `POST /Session/login`
- **Descrição:** Autentica com e-mail e senha, retornando o token JWT.
- **Autenticação:** Nenhuma.
- **Request Body:**
  ```json
  {
    "email": "string",
    "password": "string"
  }
  ```
- **Responses:**
  - `200 OK`: `"eyJhbGciOi..."` ou `{"token": "eyJhbGciOi..."}`
  - `401 Unauthorized`: Credenciais inválidas.

### `GET /Session/me`
- **Descrição:** Retorna os dados do usuário autenticado na sessão atual.
- **Autenticação:** `Bearer <JWT>`.
- **Responses:**
  - `200 OK`: `{"id": "string", "name": "string", "email": "string", "walletAddress": "string"}`
  - `401 Unauthorized`: Sessão expirada ou ausente.

---

## 3. Endpoints do Módulo Wallet

### `POST /Wallet/create`
- **Descrição:** Solicita ao Orquestrador a criação de um par de chaves institucionais/custodiadas.
- **Autenticação:** `Bearer <JWT>`.
- **Request Body:** `{}`
- **Payload Bruto do Backend:**
  ```json
  {
    "PublicKey": "0x4A6b9C...",
    "PrivateKey": "0xDEADBEEF...",
    "Address": "0x4A6b9C..."
  }
  ```
- **Payload Sanitizado pelo Cliente (`stripPrivateKeys`):**
  ```json
  {
    "PublicKey": "0x4A6b9C...",
    "Address": "0x4A6b9C..."
  }
  ```

### `POST /Wallet/balance`
- **Descrição:** Consulta o saldo consolidado de tokens da carteira.
- **Autenticação:** `Bearer <JWT>`.
- **Request Body:**
  ```json
  {
    "walletAddress": "0x4A6b9C..."
  }
  ```
- **Responses:**
  - `200 OK`: `{"balance": 1250.00, "currency": "DTC", "assets": [...]}`

### `POST /Wallet/transfer`
- **Descrição:** Executa transferência financeira entre endereços.
- **Autenticação:** `Bearer <JWT>`.
- **Headers Opcionais:** `Idempotency-Key: <UUID>`
- **Request Body:**
  ```json
  {
    "fromAddress": "string",
    "toAddress": "string",
    "amount": 100.50,
    "notes": "string?"
  }
  ```
- **Responses:**
  - `200 OK`: `{"txHash": "0x...", "status": "settled", "amount": 100.50}`
  - `400 Bad Request`: Saldo insuficiente ou endereço inválido.

---

## 4. Endpoints de Payment Requests & Keys

| Método | Endpoint | Descrição |
|:---|:---|:---|
| `POST` | `/payment-requests` | Cria solicitação de cobrança (`payeeAddress`, `amount`, `memo`) |
| `GET` | `/payment-requests/{id}` | Recupera dados de uma solicitação de cobrança |
| `POST` | `/payment-requests/{id}/cancel` | Cancela uma solicitação ativa |
| `GET` | `/payment-requests/{id}/status` | Consulta status em tempo real da cobrança |
| `POST` | `/payment-keys` | Cria chave de pagamento estática reutilizável |
| `POST` | `/payment-keys/resolve` | Resolve endereço e regras atreladas a uma chave de pagamento |

---

## 5. Mapeamento de Exceções

O cliente converte status HTTP em exceções tipadas de `ApiException`:

| Status HTTP | Código da Exceção (`code`) | Comportamento no Front-end |
|:---:|:---:|:---|
| `401` | `unauthorized` | Expira sessão local, remove token e redireciona para login |
| `403` | `forbidden` | Exibe mensagem de permissão negada |
| `404` | `not_found` | Exibe aviso de recurso inexistente |
| `500+` | `server_error` | Exibe mensagem amigável de falha de infraestrutura |
| `Timeout` | `timeout` (`408`) | Lança `NetworkTimeoutException` com opção de retry |

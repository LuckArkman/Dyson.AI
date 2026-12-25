# Sprint 04 — Cliente HTTP Orquestrador e Interceptor stripPrivateKeys

**Status:** concluída  
**Data:** 2026-10-26  

---

## 1. Objetivo

Portar e estender para o Flutter Web o cliente HTTP seguro de integração com o Orquestrador (`:5001`), implementando remoção compulsória e recursiva de qualquer representação de `privateKey` nas respostas JSON, injeção automática de Bearer JWT, tratamento tipado de códigos de status HTTP (401, 403, 404, 500) e suporte a timeout configurável com emissão de documentação OpenAPI parcial.

---

## 2. Escopo executado

- **Hierarquia de Exceções (`lib/core/errors/app_exception.dart`):**
  - `AppException` e `DomainError`.
  - `ApiException`: armazena `statusCode`, `code` e getters booleanos semânticos (`isUnauthorized`, `isForbidden`, `isNotFound`, `isServerError`).
  - `NetworkTimeoutException`: subclasse específica com código `timeout` e status `408`.
- **Cliente HTTP Seguro (`lib/data/network/orquestrador_api.dart`):**
  - Método puro e recursivo `stripPrivateKeys()` expurgando campos sensíveis (`privateKey`, `PrivateKey`, `private_key`, `secret`, `seed`, `mnemonic`) em objetos aninhados e listas.
  - Injeção automática do cabeçalho `Authorization: Bearer <token>` nas requisições autenticadas.
  - Injeção opcional do cabeçalho de idempotência `Idempotency-Key` no endpoint de transferências.
  - Timeout padronizado de 15 segundos (configurável via construtor).
  - Wrapper Provider para injeção via Riverpod (`orquestradorApiProvider`).
- **Endpoints Implementados:**
  - **Session:** `register`, `login` e `me`.
  - **Wallet:** `createWallet`, `balance`, `history` e `transfer`.
  - **Payment Requests:** `createPaymentRequest`, `getPaymentRequest`, `cancelPaymentRequest` e `paymentRequestStatus`.
  - **Payment Keys:** `createPaymentKey` e `resolvePaymentKey`.
- **Documentação de Contratos:**
  - Especificação OpenAPI parcial em [`D.AI-Chain/docs/OPENAPI_ORCHESTRATOR_PARTIAL.md`](../OPENAPI_ORCHESTRATOR_PARTIAL.md).

---

## 3. Análise técnica e postura de segurança

1. **Garantia de Não-Vazamento de Segredos (Zero PK no Navegador):**
   - O endpoint `POST /Wallet/create` do Orquestrador original retorna tanto `PublicKey` quanto `PrivateKey`.
   - No Flutter Web, o `_decodeMap()` e `_decodeAny()` interceptam imediatamente o payload bruto decodificado antes que ele seja disponibilizado a qualquer repositório ou controller, garantindo que `privateKey` seja completamente apagada da memória.
   - O `AppLogger` atua em segunda camada, garantindo que qualquer tentativa inadvertida de logar um payload bruto mascare automaticamente chaves de 64 caracteres ou campos sensíveis.
2. **Resiliência a Timeout e Redes Instáveis:**
   - Todas as chamadas remotas utilizam `_sendWithTimeout()`, evitando travamento de spinners indefinidos no navegador em caso de queda de conexão.

---

## 4. Arquivos criados / modificados

| Path | Ação | Descrição |
|:---|:---:|:---|
| `lib/core/errors/app_exception.dart` | Criado | Hierarquia de exceções da aplicação e da camada HTTP |
| `lib/data/network/orquestrador_api.dart` | Criado | Cliente HTTP do Orquestrador com `stripPrivateKeys` e Riverpod |
| `docs/OPENAPI_ORCHESTRATOR_PARTIAL.md` | Criado | Documentação em Markdown dos contratos do Orquestrador consumidos |
| `test/data/network/orquestrador_api_test.dart` | Criado | Testes unitários com `MockHttpClient` cobrindo sanitização, autenticação e erros |

---

## 5. Testes executados

| Suíte de Testes | Quantidade | Resultado |
|:---|:---:|:---:|
| `flutter analyze` | 0 avisos / 0 lints | **PASS** |
| `orquestrador_api_test.dart` | 9 testes (strip PK, createWallet, auth, idempotency, 401, 403, 404, 500, timeout) | **PASS** |
| `app_config_test.dart` | 4 testes | **PASS** |
| `app_logger_test.dart` | 4 testes | **PASS** |
| `chain_id_guard_test.dart` | 5 testes | **PASS** |
| `network_mismatch_banner_test.dart` | 2 testes | **PASS** |
| `primary_button_test.dart` | 3 testes | **PASS** |
| `status_chip_test.dart` | 2 testes | **PASS** |
| `app_shell_test.dart` | 3 testes | **PASS** |
| `smoke_app_test.dart` | 1 teste | **PASS** |
| **Total da Suíte** | **34 testes automatizados** | **PASS (34/34)** |

---

## 6. Critérios de aceitação (AC)

| Requisito | Critério | Status |
|:---|:---|:---:|
| **AC-01** | `stripPrivateKeys` recursivo elimina todas as ocorrências de chave privada | **PASS** |
| **AC-02** | `createWallet` nunca expõe chave privada na saída | **PASS** |
| **AC-03** | Mapeamento estrito de erros 401, 403, 404 e 500 | **PASS** |
| **AC-04** | Timeout esgotado lança `NetworkTimeoutException` sem crash | **PASS** |
| **AC-05** | Documentação `OPENAPI_ORCHESTRATOR_PARTIAL.md` gerada | **PASS** |

---

## 7. Próxima Sprint

**Sprint 05 — Container Docker Compose, Nginx e CORS**:
- `Dockerfile` multi-stage: compilação do Flutter Web e publicação em imagem Nginx Alpine leve.
- Configuração de `nginx.conf` com suporte a SPA (`try_files $uri /index.html;`) e cabeçalhos de segurança básicos.
- Integração no `docker-compose.yml` da D.AI-Chain expondo o serviço na porta **`8088`**.
- Verificação de CORS entre `http://localhost:8088` e as APIs nos hosts `:5001` e `:5097`.

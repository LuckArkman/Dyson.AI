# Catálogo de Lacunas de Autenticação (A09 / A10) & Matriz de Erros (A11)

**Data de Emissão:** 26/10/2026  
**Escopo:** Frontend Flutter Web (`daichain_web`) & Backend Orquestrador (`Orquestrador/Controllers/SessionController.cs`)  
**Status:** Fechamento da Fase B (Identidade & Sessão)  
**Diretriz Canônica:** *Sem endpoint = sem simulação falsa de envio de e-mails ou promessas irreais de segurança.*

---

## 1. Visão Geral das Lacunas (Gaps) Identificadas

Durante a auditoria arquitetural dos controladores de sessão do Orquestrador (`Orquestrador/Controllers/SessionController.cs`), foram mapeados os seguintes métodos disponíveis:

| Método HTTP | Rota | Implementado | Propósito |
|---|---|:---:|---|
| `POST` | `/api/Session/register` | ✅ | Criação de conta com hash bcrypt e geração de JWT |
| `POST` | `/api/Session/login` | ✅ | Validação de credenciais e emissão de JWT |
| `GET` | `/api/Session/me` | ✅ | Leitura dos dados do perfil autenticado |
| `PUT` | `/api/Session/me` | ✅ | Atualização do nome e metadados de onboarding |
| `POST` | `/api/Session/recovery` | ❌ | **Inexistente** (Lacuna A09) |
| `POST` | `/api/Session/recovery/confirm` | ❌ | **Inexistente** (Lacuna A09) |
| `POST` | `/api/Session/mfa/setup` | ❌ | **Inexistente** (Lacuna A10) |
| `POST` | `/api/Session/mfa/verify` | ❌ | **Inexistente** (Lacuna A10) |

Em observância ao princípio de **Honestidade de UX e Segurança**, o frontend **não** implementa telas falsas com spinners simulados ou mensagens como *"Verifique sua caixa de entrada"* para serviços que não existem no backend. Em vez disso, rotas dedicadas (`/auth/recovery` e `/auth/mfa`) renderizam a página explicativa `FeatureUnavailablePage` com os identificadores dos tickets de engenharia, endpoints planejados e alternativas viáveis para o usuário.

---

## 2. Especificação do Backlog de Backend

### 2.1. Ticket `DAICHAIN-BACKEND-A09`: Fluxo de Recuperação de Senha

* **Prioridade:** Alta (Roadmap Fase C/D)
* **Objetivo:** Permitir que usuários de contas custodiais redefinam suas senhas esquecidas de forma segura e auditável.
* **Pré-requisitos de Infraestrutura:**
  1. Provedor de e-mail transacional (SMTP seguro, SendGrid, Mailgun ou AWS SES).
  2. Tabela/Coleção no MongoDB: `PasswordResetTokens` com campos:
     - `userId` (ObjectId)
     - `tokenHash` (SHA-256 do token alfanumérico descartável)
     - `expiresAt` (TTL índice de 15 a 30 minutos)
     - `consumed` (boolean)
* **Endpoints a serem criados em `SessionController.cs`:**

#### `POST /api/Session/recovery/request`
* **Request:**
  ```json
  {
    "email": "usuario@exemplo.com"
  }
  ```
* **Comportamento:** Sempre responder HTTP 200 `{ "success": true }` (mesmo se o e-mail não existir) para evitar enumeração de contas. Se o e-mail existir, gerar token criptográfico e despachar mensagem com link temporário: `https://app.daichain.io/auth/recovery?token={token}`.

#### `POST /api/Session/recovery/confirm`
* **Request:**
  ```json
  {
    "token": "a1b2c3d4e5f6...",
    "newPassword": "MinhaNovaSenhaForte@2026"
  }
  ```
* **Comportamento:** Validar validade e expiração do token, hashear a nova senha com bcrypt, invalidar o token e revogar sessões ativas existentes.

---

### 2.2. Ticket `DAICHAIN-BACKEND-A10`: Autenticação Multifator (MFA / 2FA TOTP)

* **Prioridade:** Média-Alta (Segurança Institucional)
* **Objetivo:** Adicionar camada de segundo fator para autenticação e operações sensíveis de custódia.
* **Pré-requisitos de Infraestrutura:**
  1. Biblioteca TOTP compatível com RFC 6238 (ex: `OtpNet` em C# .NET).
  2. Campo criptografado `mfaSecret` e flag `mfaEnabled` no documento de usuário (`User.cs`).
  3. Códigos de emergência / backup (Backup Codes) com hash seguro.
* **Endpoints a serem criados em `SessionController.cs`:**

#### `POST /api/Session/mfa/setup`
* **Autenticação:** Requer JWT Bearer ativo.
* **Response:**
  ```json
  {
    "secretUri": "otpauth://totp/DAI%20Chain:usuario%40exemplo.com?secret=JBSWY3DPEHPK3PXP&issuer=DAI%20Chain",
    "manualKey": "JBSWY3DPEHPK3PXP",
    "backupCodes": ["1a2b-3c4d", "5e6f-7g8h", ...]
  }
  ```

#### `POST /api/Session/mfa/verify`
* **Request:**
  ```json
  {
    "totpCode": "123456"
  }
  ```
* **Comportamento:** Valida a janela de tempo do código TOTP e ativa `mfaEnabled = true`.

#### Alteração em `POST /api/Session/login`:
* Se o usuário tiver `mfaEnabled == true`:
  * Em vez de retornar o JWT final, o backend responde HTTP 200 com:
    ```json
    {
      "mfaRequired": true,
      "tempSessionToken": "jwt_temporario_de_escopo_mfa"
    }
    ```
  * O frontend apresenta o prompt de 6 dígitos e chama `POST /api/Session/login/mfa`.

---

## 3. Matriz Canônica de Erros de Autenticação (A11)

A classe `AuthErrorCatalog` centraliza os códigos de erro, códigos HTTP, mensagens para o usuário e detalhes de diagnóstico de engenharia:

| Código Interno | HTTP | Título | Mensagem ao Usuário | Ação Recomendada | Detalhes Técnicos |
|---|---|---|---|---|---|
| `unauthorized` | 401 | Credenciais Inválidas | O e-mail ou senha informados estão incorretos, ou a sessão atual expirou. | Verifique a digitação da sua senha ou realize um novo login. | Retornado por `/Session/login` ou `/Session/me` expirado. |
| `forbidden` | 403 | Acesso Não Autorizado | Sua conta não possui permissão para executar esta operação. | Contate os administradores se acreditar que isto é um erro. | Falha de autorização de papel/permissão. |
| `not_found` | 404 | Usuário Não Encontrado | Não foi possível localizar o cadastro solicitado no sistema. | Confirme se o e-mail de acesso foi digitado corretamente. | Retornado na busca por ID/e-mail no Orquestrador. |
| `email_conflict` | 409 | E-mail Já Cadastrado | O e-mail informado já possui uma conta ativa no ecossistema. | Faça login com sua senha existente ou utilize outro e-mail. | Retornado por `/Session/register` em colisão de chave única. |
| `rate_limit` | 429 | Muitas Tentativas | Detectamos muitas tentativas consecutivas de acesso. | Aguarde alguns minutos antes de tentar novamente. | Bloqueio de proteção contra força bruta no API Gateway/Kestrel. |
| `timeout` | 408 | Tempo Limite Esgotado | O servidor demorou muito para responder à solicitação. | Verifique sua conexão e tente novamente. | Limite de timeout (15s) atingido no cliente HTTP. |
| `connection_error` | — | Falha de Conexão com o Nó | Não foi possível estabelecer contato com a API (:5001). | Verifique se o container docker do Orquestrador está ativo. | Falha de socket, DNS, CORS ou porta inacessível. |
| `server_error` | 500 | Instabilidade no Servidor | Ocorreu uma falha interna nos serviços do Orquestrador. | Tente novamente em instantes. A equipe foi notificada. | Exceção não tratada na camada C# .NET. |
| `unknown_error` | — | Erro Inesperado | Ocorreu uma falha não identificada durante a operação. | Recarregue a página ou refaça a operação. | Fallback resiliente para exceções genéricas. |

---

## 4. Conclusão da Fase B

Com a Sprint 10:
* O fluxo de autenticação, onboarding, consentimentos legais e catálogo de erros está 100% estabilizado, testado e documentado.
* Nenhuma promessa de segurança falsa existe no código.
* As bases estão estabelecidas para o início da **Fase C: Gestão de Carteira e Transações on-chain**.

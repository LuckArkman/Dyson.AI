# Especificação e Mapeamento de DTOs — Módulo Session

Este documento detalha os contratos de dados, campos suportados, regras de mutabilidade e análise de divergência de schema entre o backend Orquestrador C# (`SessionController.cs`, `AuthService.cs`) e o cliente Flutter Web `daichain_web`.

---

## 1. Contratos de API do Módulo Session

### 1.1 `GET /api/Session/me` (Consulta de Perfil)
- **Autenticação:** Requer cabeçalho `Authorization: Bearer <JWT>`.
- **Origem dos dados:** `AuthService.GetAccount(userId)` mapeando a entidade `User`.
- **Payload retornado pelo Orquestrador:**
  ```json
  {
    "id": "e4b2d184-2a62-4b2a-bf32-6a7516d24602",
    "personalName": "Alice Silva",
    "userName": "alicesilva",
    "nickname": "Alice",
    "email": "alice@daichain.io",
    "walletAddress": "0x71C634C2447934366130ef50c1E21980327f3B29",
    "authMethod": "Traditional",
    "createdAt": "2026-10-26T12:00:00Z"
  }
  ```

---

### 1.2 `PUT /api/Session/me` (Atualização de Perfil)
- **Autenticação:** Requer cabeçalho `Authorization: Bearer <JWT>`.
- **DTO C# no Backend:** `Dtos.UpdateProfileRequest`
  ```csharp
  namespace Dtos;

  public class UpdateProfileRequest
  {
      public string PersonalName { get; set; } = string.Empty;
      public string UserName { get; set; } = string.Empty;
      public string Nickname { get; set; } = string.Empty;
  }
  ```
- **Campos Aceitos:**
  - `personalName` (string, obrigatório, >= 2 caracteres)
  - `userName` (string, opcional, identificador alfanumérico)
  - `nickname` (string, opcional, apelido amigável)
- **Resposta Sucesso (200 OK):**
  ```json
  {
    "success": true
  }
  ```
- **Respostas de Erro:**
  - `401 Unauthorized`: Token ausente, inválido ou expirado (desencadeia expiração imediata e re-login na web).
  - `404 Not Found`: Usuário não encontrado no banco de dados.
  - `500 Internal Server Error`: Falha interna de persistência.

---

## 2. Matriz de Mutabilidade de Campos

| Campo | Leitura (`GET /me`) | Edição (`PUT /me`) | Motivo e Risco de Segurança |
|---|---|---|---|
| `PersonalName` | Sim | **Sim** | Nome de exibição público do usuário no ecossistema. |
| `UserName` | Sim | **Sim** | Handle identificador (`@username`) para marcação em transações. |
| `Nickname` | Sim | **Sim** | Apelido amigável ou de comunidade. |
| `Email` | Sim | **NÃO** | E-mail é a chave primária de autenticação e recuperação. Alteração exigiria confirmação de e-mail e re-autenticação segura para mitigar sequestro de conta (Account Takeover). |
| `WalletAddress` | Sim | **NÃO** | Endereço Web3 vinculado à identidade. Sob a arquitetura *Client-Custody*, o vínculo de carteira possui garantias criptográficas e não pode ser sobrescrito arbitrariamente. |
| `Id` | Sim | **NÃO** | GUID estático gerado na criação da conta no banco de dados. |
| `AuthMethod` | Sim | **NÃO** | Metadado de governança (`Traditional`, `Web3`, etc.). |
| `CreatedAt` | Sim | **NÃO** | Carimbo de data/hora imutável de criação. |
| `PrivateKey` | **NÃO** (Omitido) | **NÃO** | **Política Zero Private Keys:** Strip recursivo compulsório (`stripPrivateKeys`) tanto na serialização quanto no cliente HTTP Flutter Web. |

---

## 3. Análise de Divergências de Schema (MongoDB vs C# Models)

1. **Casing (CamelCase vs PascalCase):**
   - O ASP.NET Core desserializa JSON em camelCase por padrão (`personalName`, `userName`, `nickname`).
   - Algumas entidades legadas no MongoDB podem conter chaves em PascalCase (`PersonalName`, `UserName`).
   - O cliente Flutter Web implementa normalização resiliente, conferindo `user['PersonalName'] ?? user['personalName'] ?? user['name']`.
2. **Campos Opcionais Nulos:**
   - No backend, `UserName` e `Nickname` podem ser `null` ou strings vazias caso o usuário tenha se registrado apenas com `Name` e `Email`.
   - O formulário Flutter trata campos vazios de forma graciosa, convertendo strings vazias em `null` para evitar poluição no banco.

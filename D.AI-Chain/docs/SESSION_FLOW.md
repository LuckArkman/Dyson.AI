# Ciclo de Vida e Fluxo de Sessão Web — DAI Chain

Este documento detalha o fluxo de autenticação, proteção de rotas (Route Guard), sincronização de perfil (`GET /Session/me`) e política de expiração/logout na aplicação Flutter Web `daichain_web`.

---

## 1. Diagrama de Sessão e Guardas de Rota

```mermaid
sequenceDiagram
    autonumber
    actor User as Usuário Web
    participant Router as GoRouter (refreshListenable)
    participant Auth as AuthNotifier / AuthState
    participant Store as SessionTokenStore (Memória)
    participant Api as OrquestradorApi (Bearer)
    participant Backend as Orquestrador (:5001)

    Note over User,Backend: 1. Acesso Inicial ou Deep Link Protegido
    User->>Router: Acessa /wallet
    Router->>Auth: Verifica authState.isAuthenticated
    Auth-->>Router: false (não autenticado)
    Router-->>User: Redireciona para /auth/login?from=%2Fwallet

    Note over User,Backend: 2. Login com Sucesso
    User->>Auth: login(email, password)
    Auth->>Backend: POST /Session/login {email, password}
    Backend-->>Auth: 200 OK {token: "JWT_TOKEN"}
    Auth->>Store: setToken("JWT_TOKEN")
    Auth->>Api: setToken("JWT_TOKEN")
    Auth->>Backend: GET /Session/me (Bearer JWT)
    Backend-->>Auth: 200 OK {PersonalName, Email, WalletAddress, Id}
    Auth->>Auth: state = AuthState(authenticated, token, user)
    Auth-->>Router: notifyListeners() via RouterRefreshNotifier
    Router-->>User: Redireciona para /wallet (destino original)

    Note over User,Backend: 3. Consulta de Perfil Read-Only
    User->>Router: Navega para /profile
    Router-->>User: Renderiza ProfilePage
    User->>Auth: fetchProfile()
    Auth->>Backend: GET /Session/me (Authorization: Bearer)
    Backend-->>Auth: 200 OK {dados atualizados}
    Auth->>Auth: state.copyWith(user: dados)

    Note over User,Backend: 4. Tratamento de 401 (Token Expirado sem Refresh)
    User->>Auth: Chamada de API após expiração
    Auth->>Backend: GET /Session/me
    Backend-->>Auth: 401 Unauthorized
    Auth->>Store: clear() (evicção imediata da memória)
    Auth->>Api: setToken(null)
    Auth->>Auth: state = AuthState(unauthenticated, "Sessão expirada")
    Auth-->>Router: notifyListeners()
    Router-->>User: Ejetado imediatamente para /auth/login?from=%2Fprofile

    Note over User,Backend: 5. Logout Manual pelo Usuário
    User->>User: Clica "Encerrar Sessão" no Shell ou Perfil
    User->>Auth: logout()
    Auth->>Store: clear()
    Auth->>Api: setToken(null)
    Auth->>Auth: state = AuthState(unauthenticated)
    Auth-->>Router: notifyListeners()
    Router-->>User: Redireciona para /auth/login
```

---

## 2. Decisão de Arquitetura: Token Expiry sem Endpoint de Refresh

O backend Orquestrador C# (`Orquestrador/Controllers/SessionController.cs`) não fornece atualmente um endpoint de rotação silenciosa (`POST /Session/refresh`).

### Política Adotada:
1. **Evicção Imediata:** Ao receber qualquer resposta `401 Unauthorized` da API do Orquestrador, o `OrquestradorApi` dispara uma `ApiException(isUnauthorized: true)`.
2. **Desconexão Forçada:** O `AuthNotifier` intercepta a exceção `401`, limpa o token mantido em memória no `SessionTokenStore` e altera o estado para `AuthStatus.unauthenticated`.
3. **Reativação do Router Guard:** O `RouterRefreshNotifier` aciona `notifyListeners()`, fazendo o `GoRouter` reavaliar a rota atual e ejetar o usuário para `/auth/login?from=<ROTA_ATUAL>`.
4. **Preservação de Contexto:** Ao completar novamente o login, o usuário é retornado automaticamente para a página que tentava acessar.

---

## 3. Matriz de Rotas e Permissões

| Rota | Tipo | Comportamento não autenticado | Comportamento autenticado |
|---|---|---|---|
| `/` (Dashboard) | Protegida | Redireciona para `/auth/login?from=%2F` | Renderiza Dashboard no `AppShell` |
| `/wallet` | Protegida | Redireciona para `/auth/login?from=%2Fwallet` | Renderiza Carteira Web3 |
| `/trade` | Protegida | Redireciona para `/auth/login?from=%2Ftrade` | Renderiza Negociação & Marketplace |
| `/settings` | Protegida | Redireciona para `/auth/login?from=%2Fsettings` | Renderiza Ajustes do Sistema |
| `/profile` | Protegida | Redireciona para `/auth/login?from=%2Fprofile` | Renderiza Perfil da Conta Read-Only |
| `/auth/login` | Pública | Exibe formulário de Login | Redireciona para `from` ou `/` |
| `/auth/register` | Pública | Exibe formulário de Cadastro | Redireciona para `from` ou `/` |
| `/design-system` | Pública | Exibe Story / Showroom de Componentes | Exibe Story / Showroom de Componentes |

---

## 4. Segurança no Flutter Web

- **Zero Chaves Privadas em LocalStorage:** As chaves privadas nunca são solicitadas nem trafegadas nas sessões de conta de acesso.
- **Armazenamento de JWT Volátil:** O JWT é mantido estritamente em memória RAM através do `SessionTokenStore`, impedindo leitura indevida por scripts maliciosos de terceiros no browser (mitigação contra XSS persistente).

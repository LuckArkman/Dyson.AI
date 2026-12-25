# Sprint 07 — Session Gate, Me, Logout

## 1. Objetivo Executivo
Implementar proteção e guarda reativa de rotas no `GoRouter` (`refreshListenable`), sincronização do perfil autenticado via `GET /Session/me`, limpeza total de sessão em memória no logout e tratamento resiliente de expiração de token (401) sem endpoint de refresh.

---

## 2. Escopo e Entregas

1. **Guarda de Rotas (Route Guard):**
   - Implementação de `appRouterProvider` com `refreshListenable` acionado reativamente por `RouterRefreshNotifier` a cada mutação de `authStateProvider`.
   - Redirecionamento compulsório de usuários não autenticados de rotas protegidas (`/`, `/wallet`, `/trade`, `/settings`, `/profile`) para `/auth/login?from=${encode(origem)}`.
   - Redirecionamento automático de usuários autenticados que visitam rotas de auth (`/auth/login`, `/auth/register`) de volta ao destino original `from` ou à raiz (`/`).

2. **Sincronização de Perfil Read-Only (`/profile` & `GET /Session/me`):**
   - Criação da página `ProfilePage` (`lib/features/profile/profile_page.dart`) com visual glassmorphism, exibindo:
     - Avatar inicial com cores da marca Aethom (Dourado / Slate).
     - Nome do Usuário (`PersonalName` / `name`).
     - E-mail institucional / de acesso (`Email` / `email`).
     - Endereço de Carteira vinculado (`WalletAddress` / `walletAddress`) em fonte monoespaçada com opção de seleção.
     - Identificador interno da conta no Orquestrador (`Id`).
     - Selo de custódia segregada (Zero Private Keys no Web).
     - Botão de recarregamento manual (`fetchProfile()`).
     - Botão de confirmação de encerramento de sessão com diálogo modal.

3. **Logout & Invalidação de Estado:**
   - O método `logout()` no `AuthRepository` limpa o token mantido em memória no `SessionTokenStore` e desvincula os headers de autorização do `OrquestradorApi`.
   - `AuthNotifier` atualiza o estado para `AuthStatus.unauthenticated`, disparando a expulsão imediata para a tela de login via `refreshListenable`.

4. **Tratamento de Token Expiry (401):**
   - Como o backend Orquestrador C# não fornece endpoint para refresh token, requisições que retornam `401 Unauthorized` disparam evicção instantânea do token da memória e forçam o usuário a refazer o login, preservando o destino original que estava sendo acessado.

5. **Shell Visual Enriquecido (`AppShell`):**
   - **Desktop (>=800px):** Trailing da `NavigationRail` exibe avatar com a inicial do usuário e seu nome/e-mail, navegando para `/profile` ao clique; caso deslogado, exibe botão de "Entrar".
   - **Mobile (<800px):** Barra superior (`AppBar`) exibe botão circular de perfil com avatar caso autenticado, ou botão "Entrar" caso deslogado.

---

## 3. Arquivos Criados e Modificados

- `lib/app/router.dart`: Refatoração para `appRouterProvider` com `refreshListenable`, `RouterRefreshNotifier`, guarda de rotas com query param `from` e rota `/profile`.
- `lib/app/daichain_web_app.dart`: Vinculação de `routerConfig` ao `appRouterProvider`.
- `lib/data/repositories/auth_repository.dart`: Adicionados métodos `getMe()` e `fetchProfile()` com tratamento automático de 401.
- `lib/features/auth/login_page.dart`: Redirecionamento inteligente para `from ?? '/'` após login bem-sucedido.
- `lib/features/auth/register_page.dart`: Redirecionamento inteligente para `from ?? '/'` após cadastro e auto-login.
- `lib/features/profile/profile_page.dart`: Interface completa e responsiva de exibição de dados da conta e confirmação de logout.
- `lib/ui/shell/app_shell.dart`: Componentes visuais de avatar, email e perfil no desktop e mobile.
- `test/app/router_guard_test.dart`: 4 novos testes unitários e de integração de navegação e guarda de rotas.
- `test/features/profile/profile_page_test.dart`: 3 novos testes de renderização de perfil, atualização e diálogo de logout.
- `test/ui/shell/app_shell_test.dart`: Atualizado para validar novo avatar/nome e navegação protegida.
- `test/ui/components/network_mismatch_banner_test.dart`: Atualizado para ambiente autenticado.
- `docs/SESSION_FLOW.md`: Diagrama de sequência completo do ciclo de vida da sessão e guarda de rotas.

---

## 4. Evidências de Teste e Qualidade

- **Análise Estática (`flutter analyze`):** 0 avisos, 0 erros.
- **Suíte de Testes Automatizados (`flutter test`):** 54 testes executados e aprovados (100% de sucesso).
- **Critério de Aceitação:** Rotas protegidas comprovadamente inacessíveis sem JWT; tentativas de acesso não autenticado redirecionam para `/auth/login?from=...`; expiração 401 e logout ejetam imediatamente para login.

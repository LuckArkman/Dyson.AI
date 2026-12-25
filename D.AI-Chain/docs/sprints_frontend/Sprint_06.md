# Sprint 06 — Telas de Autenticação (Login / Register) e Gestão de Sessão

**Status:** concluída  
**Data:** 2026-10-26  

---

## 1. Objetivo

Implementar a interface de usuário e o fluxo completo de autenticação da plataforma Aethom / DAI Chain para os fluxos **A02 (Registro)** e **A03 (Login)**, com validação estrita de formulários, tratamento e mapeamento amigável de erros de API (401, 409, 500), estados de loading, navegação pós-login e armazenamento seguro de token JWT em memória volátil de processo, respeitando a separação conceitual entre conta de acesso e carteira on-chain.

---

## 2. Escopo executado

- **Validação de Formulários (`lib/features/auth/auth_validators.dart`):**
  - Validação de nome completo (obrigatório, mínimo 2 caracteres).
  - Validação estrita de formato de e-mail por Regex.
  - Validação de senha (mínimo 6 caracteres).
  - Validação de igualdade entre senha e confirmação no cadastro.
- **Camada de Domínio e Estado (`lib/domain/auth/auth_state.dart`):**
  - Modelo `AuthState` imutável com `Equatable` gerenciando `status` (`unauthenticated`, `authenticating`, `authenticated`, `error`), `token`, `user` e `errorMessage`.
- **Repositório e Notifier (`lib/data/repositories/auth_repository.dart`):**
  - `AuthRepository`: consome `OrquestradorApi` (`/Session/login`, `/Session/register`, `/Session/me`) e despacha para `SessionTokenStore`.
  - Tratamento de resposta nula (`Ok(null)`) ou HTTP 401 como credenciais inválidas.
  - Mapeamento de conflito de e-mail (HTTP 409) com mensagem em português claro.
  - Auto-login automático pós-registro com sucesso.
  - `AuthNotifier` e providers Riverpod (`authStateProvider`, `authRepositoryProvider`, `sessionTokenStoreProvider`).
- **Telas de Autenticação Responsivas:**
  - `LoginPage` (`lib/features/auth/login_page.dart`): Formulário em `GlassPanel`, botão `PrimaryButton` com loading integrado, caixa de erro amigável e link para cadastro.
  - `RegisterPage` (`lib/features/auth/register_page.dart`): Formulário completo com nome, e-mail, senha, confirmação de senha e campo opcional para ancoragem de endereço de carteira DAI Chain.
- **Roteamento Global (`lib/app/router.dart`):**
  - Rotas `/auth/login` e `/auth/register` configuradas no nível superior do `GoRouter`.
- **Estratégia de Segurança:**
  - Armazenamento de JWT em memória (`SessionTokenStore`), descartando `localStorage` permanente para mitigar XSS persistente.
  - Documentação formal em [`D.AI-Chain/docs/JWT_STORAGE_STRATEGY.md`](../JWT_STORAGE_STRATEGY.md).

---

## 3. Análise técnica e decisões de UX

1. **Separação Conceitual entre Conta e Carteira (Anti-Confusão):**
   - Na Web3 institucional, usuários costumam confundir credenciais web com a custódia das moedas.
   - A copy das telas enfatiza:
     > *"Sua conta gerencia a autenticação e permissões no ecossistema Dyson / Aethos. A carteira Web3 on-chain é gerenciada de forma soberana e segregada."*
   - O campo de endereço de carteira no cadastro é estritamente opcional e aceita apenas a chave pública (`0x...`). Nenhuma chave privada é solicitada ou permitida.
2. **Mitigação de XSS no JWT:**
   - O token JWT é armazenado na memória heap da aplicação Dart (`_memoryToken`), impossibilitando que scripts injetados no DOM exfiltrem o token via `localStorage.getItem()`.

---

## 4. Arquivos criados / modificados

| Path | Ação | Descrição |
|:---|:---:|:---|
| `lib/core/storage/session_token_store.dart` | Criado | Store em memória volátil para tokens JWT |
| `lib/features/auth/auth_validators.dart` | Criado | Validadores puros de e-mail, senha e nome |
| `lib/domain/auth/auth_state.dart` | Criado | Estado imutável da sessão e autenticação |
| `lib/data/repositories/auth_repository.dart` | Criado | Repositório de autenticação e AuthNotifier Riverpod |
| `lib/features/auth/login_page.dart` | Criado | Tela de Login responsiva com GlassPanel e validações |
| `lib/features/auth/register_page.dart` | Criado | Tela de Registro com confirmação de senha e copy segregada |
| `lib/app/router.dart` | Modificado | Inclusão das rotas `/auth/login` e `/auth/register` |
| `docs/JWT_STORAGE_STRATEGY.md` | Criado | Decisão arquitetural de retenção em memória contra XSS |
| `test/features/auth/auth_validators_test.dart` | Criado | Testes unitários dos validadores de formulário |
| `test/data/repositories/auth_repository_test.dart` | Criado | Testes do repositório de autenticação com mock |
| `test/features/auth/login_page_test.dart` | Criado | Testes de widget da tela de login e caixa de erro |
| `test/features/auth/register_page_test.dart` | Criado | Testes de widget da tela de cadastro e confirmação de senha |

---

## 5. Testes executados

| Suíte de Testes | Quantidade | Resultado |
|:---|:---:|:---:|
| `flutter analyze` | 0 avisos / 0 lints | **PASS** |
| `auth_validators_test.dart` | 4 testes | **PASS** |
| `auth_repository_test.dart` | 4 testes | **PASS** |
| `login_page_test.dart` | 3 testes | **PASS** |
| `register_page_test.dart` | 2 testes | **PASS** |
| `orquestrador_api_test.dart` | 9 testes | **PASS** |
| `chain_id_guard_test.dart` | 5 testes | **PASS** |
| `app_logger_test.dart` | 4 testes | **PASS** |
| `app_config_test.dart` | 4 testes | **PASS** |
| `network_mismatch_banner_test.dart` | 2 testes | **PASS** |
| `primary_button_test.dart` | 3 testes | **PASS** |
| `status_chip_test.dart` | 2 testes | **PASS** |
| `app_shell_test.dart` | 3 testes | **PASS** |
| `smoke_app_test.dart` | 1 teste | **PASS** |
| **Total da Suíte** | **47 testes automatizados** | **PASS (47/47)** |

---

## 6. Critérios de aceitação (AC)

| Requisito | Critério | Status |
|:---|:---|:---:|
| **AC-01** | Fluxos de Login e Registro com validação reativa de campos | **PASS** |
| **AC-02** | Tratamento e exibição amigável de erros de API (401, 409, 500) | **PASS** |
| **AC-03** | Indicador de loading em botões desabilitando duplo clique | **PASS** |
| **AC-04** | Separação explícita de conta de acesso vs carteira na copy | **PASS** |
| **AC-05** | Armazenamento de JWT em memória volátil documentado em `JWT_STORAGE_STRATEGY.md` | **PASS** |

---

## 7. Próxima Sprint

**Sprint 07 — Route Guards e Auth Redirects**:
- Implementação de `redirect` no `GoRouter` inspecionando `authStateProvider`.
- Proteção automática de rotas autenticadas (`/wallet`, `/trade`, `/settings`).
- Redirecionamento automático de usuários não-autenticados para `/auth/login` e retorno pós-login (`fromLocation`).

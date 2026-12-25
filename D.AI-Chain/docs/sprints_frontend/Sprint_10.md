# Sprint 10 — Gaps auth (recovery/MFA) + estados de erro

## 1. Objetivo Executivo
Implementar páginas transparentes e honestas para funcionalidades de autenticação ausentes no backend (A09 — Recuperação de Senha e A10 — MFA / Autenticação Multifator), estabelecer a matriz canônica de catalogação de erros e diagnósticos de autenticação (A11 — `AuthErrorCatalog`) e fechar formalmente a **Fase B: Identidade & Sessão**.

---

## 2. Princípio Arquitetural e Análise de Segurança
> **Diretriz Canônica:** *Sem endpoint = sem simulação de envio de e-mail ou promessas falsas de segurança.*

Durante a inspeção dos contratos de API no backend (`Orquestrador/Controllers/SessionController.cs`), constatou-se que apenas os endpoints `/register`, `/login` e `/me` (GET/PUT) estão implementados. Não existem rotas de recuperação de credenciais, provedores SMTP transacionais ou rotinas TOTP/WebAuthn ativas.

Para honrar a confiança do usuário e as boas práticas de segurança:
1. **Recuperação de Senha (A09):** Nenhuma tela com spinner fingindo despachar e-mail foi construída. A rota pública `/auth/recovery` exibe a `FeatureUnavailablePage` com o ticket de engenharia (`DAICHAIN-BACKEND-A09`), endpoint planejado (`POST /api/Session/recovery`), esclarecimento técnico e canais legítimos (suporte institucional e recuperação exclusiva via Seed Phrase para chaves Web3).
2. **Autenticação em Dois Fatores (A10):** A rota `/auth/mfa` detalha o status em backlog (`DAICHAIN-BACKEND-A10`), endpoints previstos (`POST /api/Session/mfa/setup` e `/verify`) e orientações de segurança em nível de sistema operacional e biometria de hardware.

---

## 3. Escopo e Entregas

1. **Página Reutilizável de Transparência Técnica (`FeatureUnavailablePage`):**
   - Construída em `lib/features/common/feature_unavailable_page.dart`.
   - Suporta construtores de fábrica `passwordRecovery()` e `mfa()`.
   - Exibe badges contextuais (`STATUS: GAP A09 / A10`, `EM BACKLOG`), registro de engenharia com tickets rastreáveis, motivos técnicos e cards de orientação prática.
   - Navegação integrada e botões para Termos de Uso e retorno seguro.

2. **Catálogo Canônico de Erros de Autenticação (`AuthErrorCatalog` - A11):**
   - Implementado em `lib/core/errors/auth_error_catalog.dart`.
   - Mapeia centralizadamente códigos HTTP e exceções de transporte (`401 Unauthorized`, `403 Forbidden`, `404 Not Found`, `409 Conflict`, `429 Rate Limit`, `408 Timeout`, falhas de rede/offline e `500 Internal Server Error`).
   - Fornece títulos em linguagem natural, mensagens amigáveis ao usuário, diagnóstico técnico detalhado e ações corretivas recomendadas.

3. **Ponto de Entrada e Navegação:**
   - **Login:** Adicionado o link `"Esqueceu a senha?"` na `LoginPage` (`lib/features/auth/login_page.dart`) acima do campo de senha, direcionando para `/auth/recovery`.
   - **Configurações:** Adicionado o card de gestão de segurança `"Segurança e Segundo Fator (MFA / 2FA)"` na `SettingsStubPage` (`lib/features/settings/settings_stub_page.dart`), direcionando para `/auth/mfa`.
   - **Router:** Registradas as rotas `/auth/recovery` e `/auth/mfa` em `lib/app/router.dart`, liberando acesso irrestrito no Route Guard tanto para visitantes não autenticados quanto autenticados sem redirecionamento forçado para a home.

4. **Documentação e Backlog de Backend:**
   - Documento completo `docs/AUTH_GAPS_AND_ERROR_CATALOG.md` especificando os esquemas de requisição/resposta, modelo de dados no MongoDB e requisitos para futura implementação dos tickets `DAICHAIN-BACKEND-A09` e `DAICHAIN-BACKEND-A10`.

---

## 4. Arquivos Criados e Modificados

- `lib/core/errors/auth_error_catalog.dart`: Catálogo canônico de erros de autenticação (A11).
- `lib/features/common/feature_unavailable_page.dart`: Página informativa para lacunas de backend (A09/A10).
- `lib/app/router.dart`: Registro de `/auth/recovery` e `/auth/mfa` com rota pública no guard.
- `lib/features/auth/login_page.dart`: Inclusão do link de recuperação de senha.
- `lib/features/settings/settings_stub_page.dart`: Inclusão de seção de MFA com botão de acesso.
- `lib/ui/components/primary_button.dart`: Proteção contra overflow horizontal de texto em botões com ícones.
- `test/core/errors/auth_error_catalog_test.dart`: Testes unitários do catálogo de erros.
- `test/features/common/feature_unavailable_page_test.dart`: Testes de widget da página de gap.
- `test/features/auth/login_page_test.dart`: Teste do link de recuperação de senha.
- `test/app/router_guard_test.dart`: Testes de liberação pública das rotas `/auth/recovery` e `/auth/mfa`.
- `docs/AUTH_GAPS_AND_ERROR_CATALOG.md`: Especificação técnica de backlog de backend.

---

## 5. Fechamento da Fase B (Identidade & Sessão)

Com a conclusão da Sprint 10, encerra-se formalmente a **Fase B: Identidade & Sessão** (Sprints 06 a 10):
- **Sprint 06:** Formulários de Registro e Login com validação client-side e separação conceitual conta vs carteira.
- **Sprint 07:** Gate de sessão reativo no `GoRouter`, leitura de `/Session/me` e logout seguro com expurgo de tokens em memória.
- **Sprint 08:** Edição de perfil (`PUT /Session/me`) e onboarding tour em 5 etapas com persistência.
- **Sprint 09:** Documentação legal versionada (`v0`), consentimento explícito no cadastro e rodapé de compliance.
- **Sprint 10:** Tratamento honesto de lacunas arquiteturais de recuperação e MFA, sem simulações falsas, e catálogo exaustivo de erros de autenticação.

O projeto está pronto para a **Fase C: Gestão de Carteira e Transações on-chain** (Sprints 11 a 20).

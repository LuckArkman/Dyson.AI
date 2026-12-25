# Sprint 08 — Perfil Editável + Onboarding Tour

## 1. Objetivo Executivo
Implementar formulário de edição de perfil de usuário com persistência via `PUT /Session/me`, tour guiado interativo de onboarding A07 com 5 passos e navegação acessível, e controle com persistência da flag `onboardingComplete`.

---

## 2. Escopo e Entregas

1. **Cliente de Atualização de Perfil (`PUT /Session/me`):**
   - Inclusão do método `updateMe({required String personalName, String? userName, String? nickname})` em `OrquestradorApi` (`lib/data/network/orquestrador_api.dart`), injetando cabeçalho Bearer JWT, serializando o payload JSON e aplicando remoção compulsória de `privateKey` em respostas de erro ou sucesso.
   - Adição do método `updateProfile(...)` em `AuthRepository` e no `AuthNotifier` (`lib/data/repositories/auth_repository.dart`), sincronizando o estado local e re-executando `fetchProfile()` para consistência total com o Orquestrador.

2. **Formulário de Edição no Perfil (`ProfilePage`):**
   - Atualização de `ProfilePage` (`lib/features/profile/profile_page.dart`) com alternância entre modo de leitura e modo de edição:
     - Campos editáveis: `PersonalName` (Nome Completo com validação >= 2 caracteres), `UserName` (Identificador de usuário) e `Nickname` (Apelido).
     - Campos imutáveis com badge de proteção e explicação contextual: `Email` (institucional/recuperação) e `WalletAddress` (Web3 segregada sob *Client-Custody*).
     - Botões com micro-interações: "Salvar Alterações" (com spinner de carregamento), "Cancelar" (restaura valores anteriores) e feedback via SnackBar.

3. **Tour Guiado de Onboarding A07 (`OnboardingTourDialog`):**
   - Implementação de `OnboardingTourDialog` (`lib/features/onboarding/onboarding_tour_dialog.dart`) com visual glassmorphism, responsividade total e 5 passos estruturados:
     1. **Visão Geral:** Boas-vindas ao ecossistema Aethom / DAI Chain.
     2. **Dashboard:** Métricas e ativos em tempo real.
     3. **Segurança:** Custódia segregada e modelo Client-Custody (Zero Private Keys no Web).
     4. **Mercado:** Negociação & Marketplace de tokens DTC.
     5. **Identidade:** Perfil editável e personalização.
   - Navegação acessível com botões "Anterior", "Próximo" / "Concluir Tour", indicador de passos e botão "Pular".
   - Atributos Semantics para leitores de tela e acessibilidade total sem aprisionamento de foco.

4. **Persistência de Conclusão do Tour (`OnboardingStore`):**
   - Implementação de `OnboardingStore` e `onboardingStateProvider` (`lib/core/storage/onboarding_store.dart`).
   - Persistência da flag `onboardingComplete` ao clicar em "Pular", "Concluir Tour" ou fechar o diálogo.
   - Ação de "Tour Guiado" no cabeçalho do `ProfilePage` e no `AppShell` permitindo reiniciar o tour a qualquer momento.

---

## 3. Arquivos Criados e Modificados

- `lib/data/network/orquestrador_api.dart`: Adicionado método `updateMe`.
- `lib/data/repositories/auth_repository.dart`: Adicionados métodos `updateProfile` no repositório e no notifier.
- `lib/core/storage/onboarding_store.dart`: Criação do store e providers de persistência do onboarding.
- `lib/features/onboarding/onboarding_tour_dialog.dart`: Componente completo do tour com 5 passos.
- `lib/features/profile/profile_page.dart`: Implementação do modo de edição de perfil, validação e botão de reinício do tour.
- `lib/ui/shell/app_shell.dart`: Inclusão do botão de tour no AppBar mobile e trailing desktop.
- `test/data/network/orquestrador_api_update_me_test.dart`: Testes unitários do endpoint `PUT /Session/me` (Bearer, JSON payload, 401, sanitização de PK).
- `test/features/profile/profile_edit_form_test.dart`: Testes de widget para edição, validação, cancelamento e persistência.
- `test/features/onboarding/onboarding_tour_test.dart`: Testes de widget para os 5 passos, persistência de conclusão e reinício do tour.
- `docs/SESSION_PROFILE_DTO.md`: Especificação técnica dos DTOs de sessão, mutabilidade e divergências de schema.

---

## 4. Evidências de Teste e Qualidade

- **Análise Estática (`flutter analyze`):** 0 avisos, 0 erros (código 100% limpo).
- **Suíte de Testes Automatizados (`flutter test`):** 63 testes executados e aprovados (100% PASS).
- **Compilação Web (`flutter build web --release`):** Executada com sucesso gerando artefatos estáticos prontos para produção.
- **Critério de Aceitação:** Perfil salva via `PUT /Session/me` e reflete imediatamente na visualização e nas requisições subsequentes; tour de 5 passos opera de forma acessível e persiste a flag `onboardingComplete`.

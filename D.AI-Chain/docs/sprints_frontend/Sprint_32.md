# Sprint 32 — Help, FAQ, 404, maintenance (C04 • C05)

## 1. Visão Geral e Objetivos

* **Objetivo:** Implementar as superfícies institucionais de Suporte & FAQ (C04), tratamento amigável de erros de rota e deep links inválidos (C05 • 404/500) e mecanismo global de Modo de Manutenção com flag configurável.
* **Critério de Aceite (AC):** Deep link inválido → 404 amigável com recuperação rápida (botões para Início, Carteira e Suporte).
* **Stack & Padrões:** Flutter Web 3.x, Flutter Riverpod 2.6, GoRouter 14.8, Dark Theme institucional (`DaiChainColors`, `DaiChainTheme`, `GlassPanel`, `PrimaryButton`).

---

## 2. Componentes e Arquitetura Criados

### 2.1 Configuração de Modo de Manutenção (`lib/core/config/maintenance_mode.dart`)
* `MaintenanceState`: modelo imutável com `isUnderMaintenance` (suportando `--dart-define=MAINTENANCE_MODE=true` por padrão), `title`, `message`, `estimatedReturn` e `supportContact`.
* `MaintenanceNotifier`: `StateNotifier<MaintenanceState>` que permite alternância dinâmica e injeção de mensagens customizadas em tempo de execução ou testes.
* `maintenanceModeProvider`: provider Riverpod consumido pelo `appRouterProvider` e ouvido pelo `RouterRefreshNotifier`.

### 2.2 Tratamento de Erros e 404 Amigável (`lib/features/common/not_found_page.dart` e `server_error_page.dart`)
* `NotFoundPage`: interface Dark Glassmorphism exibindo código 404, badge com o caminho da rota tentada (`targetUri`), mensagem explicativa e opções de recuperação rápida:
  - Botão "Voltar ao Início" (`/`);
  - Botão "Ir para Carteira" (`/wallet`);
  - Link direto para a Central de Suporte & FAQ (`/help`).
* `ServerErrorPage`: página de erro 500 amigável para falhas inesperadas com suporte a retry e retorno.
* `MaintenancePage` (`lib/features/common/maintenance_page.dart`): tela institucional para indisponibilidade programada da rede ou migração de validadores, com exibição de previsão de retorno e canal de contato de engenharia.

### 2.3 Central de Ajuda & FAQ (`lib/features/help/`)
* `FaqItem` e `FaqCatalog` (`faq_data.dart`): catálogo de perguntas e respostas categorizadas:
  - *Geral & Rede*: Finalidade PoA, EVM Chain ID 0xAE7 (2791), taxas de rede, tempo de bloco determinístico.
  - *Carteira & Chaves*: Três modos de carteira (Custodial do Nó, Extensão Web3, Watch-Only), segurança do JWT volátil em memória.
  - *Negociação Spot*: Marketplace spot bilateral, ausência estrita de alavancagem/margem (em conformidade com `ADR_FOREX_SCOPE.md`).
  - *Contatos & Segurança*: Address book local, ativação de MFA/TOTP.
* `HelpPage` (`help_page.dart`): interface com campo de busca em tempo real com auto-filtro, chips de categoria horizontais, itens em formato Accordion expansível com `ExpansionTile` e cartões de contato direto para suporte (`suporte@daichain.org`), status da rede (`/network`) e termos legais (`/legal`).

### 2.4 Integração no Roteador (`lib/app/router.dart`)
* Configuração de `errorBuilder: (context, state) => NotFoundPage(targetUri: state.uri.toString())`.
* Guarda de redirecionamento global:
  - Quando sob manutenção (`isUnderMaintenance == true`), qualquer requisição é redirecionada para `/maintenance`.
  - Rotas `/404`, `/500`, `/maintenance`, `/help`, `/faq` adicionadas às rotas públicas (`isPublicRoute`), permitindo acesso livre sem forçar login antecipado.
* Adicionado link "Ajuda & FAQ" no rodapé global da aplicação (`LegalFooter`).

---

## 3. Cobertura de Testes (TDD)

Foram implementados 10 testes dedicados para a Sprint 32:

1. **`test/features/common/not_found_page_test.dart`**:
   - `renders 404 title, description and targetUri`: validação da renderização do código 404, rota tentada e botões de ação.
   - **`AC: Deep link inválido através do GoRouter redireciona para 404 amigável`**: simula navegação para deep link arbitrário inexistente e valida que o `errorBuilder` renderiza a `NotFoundPage` e que a navegação para "Voltar ao Início" leva ao Dashboard.
   - `botão Ir para Carteira na página 404 navega para /wallet`: validação da recuperação para a carteira.
2. **`test/features/common/maintenance_page_test.dart`**:
   - `renders MaintenancePage with default reason and status`: renderização institucional com previsão e contato.
   - `redirects any route to /maintenance when maintenanceMode is active`: valida o bloqueio preventivo e restauração dinâmica do acesso quando a flag de manutenção é desligada.
3. **`test/features/help/help_page_test.dart`**:
   - `renders header, search bar, categories and initial FAQ list`: validação de cabeçalho, barra de busca e chips de categorias.
   - `filters FAQs by search query`: busca por palavra-chave filtra perguntas e respostas dinamicamente.
   - `filters FAQs by category chip`: seleção de categoria isola os tópicos pertinentes.
   - `displays empty state when search finds no results`: estado amigável quando nenhum termo coincide.
   - `expands FAQ item to reveal detailed answer`: expansão suave do accordion exibindo a resposta completa.

---

## 4. Resultados da Validação

* **Análise Estática (`flutter analyze`):** 0 issues encontrados.
* **Testes Automatizados (`flutter test`):** **329/329 testes passando (100%)**.
* **Build Web de Produção (`flutter build web --release`):** Compilação concluída com sucesso em 62.9s.

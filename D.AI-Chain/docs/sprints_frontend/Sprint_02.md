# Sprint 02 — Design System e Layout Shell

**Status:** concluída  
**Data:** 2026-10-26  

---

## 1. Objetivo

Implementar a camada fundamental do Design System da plataforma **Aethom / DAI Chain** no Flutter Web: tokens centralizados de cor e tipografia, componentes atômicos (`DaiChainTheme`, `GlassPanel`, `PrimaryButton`, `StatusChip`) e o `AppShell` responsivo com transição dinâmica entre NavigationRail (Desktop) e NavigationBar (Mobile), conectando os 4 slots principais (Dashboard, Carteira, Negociação e Configurações).

---

## 2. Escopo executado

- **Tokens e Tema (`DaiChainTheme` & `DaiChainColors`):**
  - Paleta com Teal profundo (`#0A3D3F`), Slate (`#1A2332`), Slate Médio (`#243044`), Mist (`#B8C5C6`), Ouro (`#C9A227`), Ouro Suave (`#E8D48B`), Vidro (`#33FFFFFF`), Borda Vidro (`#44FFFFFF`) e estados operacionais (Danger, Success, Warning).
  - Tipografia unificada via Google Fonts: **Space Grotesk** para títulos/displays e **Outfit** para corpo/rótulos/botões.
  - Gradiente de atmosfera (`atmosphere`) de alto contraste e profundidade estética.
- **Componentes Atômicos:**
  - `GlassPanel`: Container com efeito de desfoque gaussiano de 12px (`BackdropFilter`), borda sutil semi-transparente e cantos arredondados configuráveis.
  - `PrimaryButton`: Botão com preenchimento em ouro, tipografia slate de alto contraste, suporte a ícone, indicador de progresso integrado (`loading`) e bloqueio contra duplo clique.
  - `StatusChip`: Chip semântico para exibição de status de transações on-chain com cores categorizadas e acessibilidade (`Semantics`).
- **Layout Responsivo (`AppShell`):**
  - Desktop (largura $\ge 800\text{px}$): `NavigationRail` com avatar da marca Aethom, expansão automática em telas largas ($\ge 1100\text{px}$) e divisor de vidro.
  - Mobile (largura $< 800\text{px}$): `AppBar` centralizada com marca em ouro/mist e `NavigationBar` inferior na base da tela.
- **Roteamento e Slots (`GoRouter`):**
  - Estrutura `ShellRoute` unificada em `/`, `/wallet`, `/trade`, `/settings` e `/design-system`.
  - Página interativa de demonstração (*Showroom / Story*) em `/design-system` para teste visual de todos os tokens e estados.

---

## 3. Análise técnica / decisões

1. **Alinhamento com o Monorepo:** Os tokens visuais foram harmonizados com a linguagem de `wallet/lib/ui/theme`, mantendo identidade corporativa Aethom sem acoplamento a plugins mobile nativos.
2. **Prevenção de Overflow em Mobile:** A barra de título da `AppBar` móvel foi implementada com `Text.rich` e `TextOverflow.ellipsis`, garantindo visualização sem quebras em dispositivos compactos de 320px a 390px.
3. **Acessibilidade e Contraste AA:** O contraste entre o texto dos botões (`DaiChainColors.slate`) e o fundo em ouro (`DaiChainColors.gold`) supera o padrão WCAG AA para elementos interativos. O mesmo rigor foi aplicado aos chips de status e textos em `mist` sobre `slate`.

---

## 4. Arquivos criados / modificados

| Path | Ação | Descrição |
|:---|:---:|:---|
| `lib/domain/tx/transaction_status.dart` | Criado | Enum e extensões com labels para status de transações |
| `lib/ui/theme/daichain_theme.dart` | Criado | Definição da paleta `DaiChainColors` e `DaiChainTheme.dark` |
| `lib/ui/components/glass_panel.dart` | Criado | Componente visual `GlassPanel` com efeito glassmorphism |
| `lib/ui/components/primary_button.dart` | Criado | Botão principal com estados ativo, loading e desabilitado |
| `lib/ui/components/status_chip.dart` | Criado | Componente para renderização de status transacional |
| `lib/ui/shell/app_shell.dart` | Criado | Shell responsivo (`NavigationRail` / `NavigationBar`) |
| `lib/features/dashboard/dashboard_page.dart` | Criado | Slot do Dashboard com widgets de resumo do design system |
| `lib/features/wallet/wallet_stub_page.dart` | Criado | Slot da Carteira Web3 |
| `lib/features/trade/trade_stub_page.dart` | Criado | Slot de Negociação & Marketplace DTC |
| `lib/features/settings/settings_stub_page.dart` | Criado | Slot de Configurações |
| `lib/features/design_system/design_system_page.dart` | Criado | Showroom / Story interativo dos componentes e tokens |
| `lib/app/router.dart` | Modificado | Configuração de `ShellRoute` com os 5 destinos |
| `lib/app/daichain_web_app.dart` | Modificado | Aplicação do `DaiChainTheme.dark` |
| `test/ui/components/primary_button_test.dart` | Criado | Testes unitários do botão (clique, loading, disabled) |
| `test/ui/components/status_chip_test.dart` | Criado | Testes unitários do status chip |
| `test/ui/shell/app_shell_test.dart` | Criado | Teste do AppShell em Desktop, Mobile e navegação entre os 4 stubs |
| `test/smoke_app_test.dart` | Atualizado | Teste de fumaça ajustado para a nova árvore do AppShell |

---

## 5. Testes executados

| Teste | Escopo | Resultado |
|:---|:---|:---:|
| `flutter analyze` | Análise estática estrita | **PASS** (0 warnings, 0 lints) |
| `primary_button_test.dart` | Ação de clique, loading state e disabled state | **PASS** (3 testes) |
| `status_chip_test.dart` | Renderização de todos os status da enum | **PASS** (2 testes) |
| `app_shell_test.dart` | Desktop NavigationRail, Mobile NavigationBar e navegação entre os 4 stubs | **PASS** (3 testes) |
| `smoke_app_test.dart` | Presença de branding Aethom / DAI Chain | **PASS** (1 teste) |
| **Total da suíte** | 9 testes de widget automatizados | **PASS (9/9)** |

---

## 6. Critérios de aceitação (AC)

| Requisito da Sprint | Critério | Status |
|:---|:---|:---:|
| **AC-01** | Tokens de cor, tipografia e tema dark aplicados | **PASS** |
| **AC-02** | `GlassPanel`, `PrimaryButton` e `StatusChip` criados | **PASS** |
| **AC-03** | `AppShell` responsivo (Rail em Desktop e Bar em Mobile) | **PASS** |
| **AC-04** | Navegação sem crash entre os 4 stubs (Dashboard, Wallet, Trade, Settings) | **PASS** |
| **AC-05** | Suíte de testes TDD verde e `flutter analyze` sem erros | **PASS** |

---

## 7. Próxima Sprint

**Sprint 03 — Configuração de ambiente e RPC node**:
- Configuração de `--dart-define` para endpoints do Orquestrador (`:5001`) e Aethos Node RPC (`:5097`).
- Definição canônica do Chain ID `0xAE7` (dec: `2791`).
- Logger estruturado e clientes de configuração tipados.

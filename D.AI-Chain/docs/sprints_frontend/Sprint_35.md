# Sprint 35 — Acessibilidade e teclado (Concluída ✅)

## 1. Resumo da Execução
- **Objetivo da Sprint:** Hardening de acessibilidade web (A11y), ordem de foco (Focus order), semântica para leitores de tela (Semantics Tree) e contraste de cores conforme as diretrizes **WCAG 2.1 AA** e as heurísticas de Web3 do **ethereum.org**.
- **Escopo:** Auditoria e implementação nas páginas e fluxos essenciais **P0** (`LoginPage`, `RegisterPage`, `SendPage`, `OrderTicketPanel`, `BuyPage`, `WalletPage`).
- **Critérios de Aceite (AC):** **Login, Send e Buy 100% usáveis exclusivamente por teclado** sem armadilhas de foco, com atalhos de submissão via `Enter`, foco visível de alto contraste e etiquetas semânticas para leitores de tela.

---

## 2. Entregáveis Técnicos

1. **`lib/ui/components/primary_button.dart`:**
   - Adicionado suporte a `focusNode`, `autofocus` e `semanticsLabel`.
   - Adicionado contorno de foco de alto contraste (borda branca de 2px) quando o botão recebe foco por teclado.
   - Envolvido em `Semantics` com flags `isButton: true`, `isEnabled` e rótulo acessível.

2. **`lib/ui/theme/daichain_theme.dart`:**
   - Adicionada configuração global de foco: `focusColor: DaiChainColors.gold.withValues(alpha: 0.25)`.
   - Borda focada dos inputs (`focusedBorder`) reforçada para 2.0px em `DaiChainColors.gold`.
   - Estilos acessíveis para botões elevados e delineados (`elevatedButtonTheme` e `outlinedButtonTheme`) com bordas nítidas ao focar.
   - Refinamento do contraste do hint text (`#94A3B8` com opacidade $\ge 0.70$) para garantir conformidade estrita com a proporção mínima de 4.5:1 da WCAG 2.1 AA.

3. **`lib/features/auth/login_page.dart` & `register_page.dart`:**
   - Encadeamento de foco suave (`TextInputAction.next` no e-mail/nome/senha e `TextInputAction.done` no campo final).
   - Submissão instantânea ao acionar `Enter` (`onFieldSubmitted: (_) => _submit()`).
   - Rótulos semânticos adicionados aos campos de texto e botões auxiliares (revelação de senha, link de recuperação e alternador de cadastro).

4. **`lib/features/wallet/send_page.dart`:**
   - Rótulos semânticos adicionados aos chips de seleção de ativo (`ChoiceChip`), campo de endereço de destino, valor e notas.
   - Tooltips e Semantics descritivos nos botões de contatos (`ContactPickerDialog`) e colar da área de transferência.
   - Envio sequencial com avanço via `Enter` direto para o Passo 2 (Revisão).
   - Botões "Editar Dados" e "Confirmar e Enviar" com suporte pleno a teclado e semântica clara.

5. **`lib/features/trading/widgets/order_ticket_panel.dart` & `buy_page.dart`:**
   - Abas "Comprar" e "Vender" encapsuladas em nós semânticos com atributos `isButton`, `isSelected` e `container: true`.
   - Campo de quantidade com `TextInputAction.done` e submissão/cálculo de preview via tecla `Enter`.
   - Atalhos percentuais (25%, 50%, 75%, MÁX) e botão de execução spot acessíveis por teclado.

6. **Documentação e Auditoria:**
   - Criado `D.AI-Chain/docs/sprints_frontend/ACCESSIBILITY_AUDIT.md` contendo:
     - Tabela de critérios WCAG 2.1 AA e heurísticas do ethereum.org.
     - Matriz de auditoria das telas P0.
     - Roteiro e diagrama de navegação exclusiva por teclado (*Keyboard-Only Walkthrough*).
     - Tabela de medição de contraste de cores.

---

## 3. Testes Automatizados TDD

- **`test/accessibility/semantics_test.dart` (4 testes):**
  1. `PrimaryButton` renderiza nó semântico com flag button e semanticsLabel.
  2. `LoginPage` expõe rótulos semânticos para leitores de tela em inputs e ações.
  3. `SendPage` expõe semântica acessível em seleção de ativo, destino, valor e botões.
  4. `OrderTicketPanel` expõe abas, presets e botão com atributos semânticos corretos.
- **`test/accessibility/keyboard_navigation_test.dart` (5 testes):**
  1. **AC Login:** usável só com teclado (preenche campos e submete com `Enter` na senha).
  2. **AC Send:** usável só com teclado (preenchimento sequencial e avanço com `Enter` para revisão).
  3. **AC Buy/OrderTicket:** usável só com teclado (quantidade submetida via `Enter`).
  4. **AC BuyPage:** avança para preview via tecla `Enter` no campo de quantidade.
  5. **Foco Visível:** `PrimaryButton` exibe anel de foco acessível quando focado por teclado via `FocusNode`.

**Total da Suíte de Testes:** **357/357 testes passando (100%)**.  
**Análise Estática (`flutter analyze`):** **0 issues**.

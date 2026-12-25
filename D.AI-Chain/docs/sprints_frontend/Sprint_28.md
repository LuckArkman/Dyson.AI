# Sprint 28 — Order Ticket Mapeado só a Buy/Sell Existentes

## 1. Resumo Executivo

- **Objetivo:** Implementar o requisito **F03 reduzido**: Boleta de negociação (Order Ticket) conectada estritamente aos fluxos canônicos de compra e venda à vista existentes (Sprint 22 • Buy e Sprint 23 • Sell) da API do Marketplace.
- **Escopo:**
  1. Criação do componente isolado e reutilizável [`OrderTicketPanel`](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/frontend/lib/features/trading/widgets/order_ticket_panel.dart).
  2. Integração do `OrderTicketPanel` dentro da estação institucional [`TradingShellPage`](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/frontend/lib/features/trading/trading_shell_page.dart).
  3. Desativação estrita de ordens **Limit e Stop** com tooltip "não suportado" e bloqueio total de chamadas de rede/API.
  4. Ativação exclusiva de ordens **A Mercado (Spot)** de Compra e Venda.
  5. Cálculo em tempo real do total estimado em USD baseado na cotação ativa.
  6. Atalhos percentuais rápidos (`25%`, `50%`, `75%`, `MÁX`) baseados no saldo real disponível do portfólio.
  7. Despacho seguro para os endpoints do Marketplace (`/trade/buy` e `/trade/sell`) com query parameters pré-preenchidos.
- **Status:** **Concluída com Sucesso (100% dos testes aprovados, build de produção validado).**
- **Critério de Aceitação Crítico (AC):** **Apenas market buy/sell ativos**; clicar em Limit/Stop jamais dispara chamadas HTTP ou de rede e exibe aviso transparente de indisponibilidade.

---

## 2. Decisões de Arquitetura e Engenharia

### 2.1. Componente Autônomo `OrderTicketPanel`
- Separado em [`order_ticket_panel.dart`](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/frontend/lib/features/trading/widgets/order_ticket_panel.dart), desacoplando a lógica da boleta da página da shell.
- Suporta callback customizado `onOrderSubmitted(isBuy, pair, amount)` para testes e integração com GoRouter para navegação em produção.
- Gerencia estado interno do formulário (aba Buy/Sell, input de quantidade, cálculo reativo de subtotal USD).

### 2.2. Política de Compliance e Tipos Desabilitados (Limit/Stop)
- Em conformidade estrita com o [`ADR_FOREX_SCOPE.md`](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/docs/sprints_frontend/ADR_FOREX_SCOPE.md) (Sprint 26):
  - O seletor **Limit / Stop** possui estilização desabilitada (`Colors.white38`), ícone de cadeado (`Icons.lock_outline_rounded`) e tooltip informativo:
    > *"Tipo de ordem não suportado no momento. A DAI Chain opera exclusivamente com liquidação spot a mercado nesta versão."*
  - Qualquer toque acidental no botão Limit/Stop exibe um SnackBar explicativo sem disparar nenhum evento de rede.
  - Apenas ordens a mercado têm botão de submissão habilitado (quando `amount > 0`).

---

## 3. Matriz de Critérios de Aceitação (AC)

| Item | Critério Exigido | Status | Evidência nos Testes |
|---|---|---|---|
| **AC01** | Clicar em Limit/Stop **NÃO** chama nenhuma API do Marketplace | **Aprovado** | `order_ticket_test.dart` (Test 1) |
| **AC02** | Tooltip e SnackBar de Limit/Stop informam "não suportado" | **Aprovado** | `order_ticket_test.dart` (Test 1) |
| **AC03** | Apenas ordens a mercado (Market Buy / Market Sell) estão ativas | **Aprovado** | `order_ticket_test.dart` (Test 2) |
| **AC04** | Alternar abas Comprar/Vender atualiza visual, rótulos e destino | **Aprovado** | `order_ticket_test.dart` (Test 2 & 6) |
| **AC05** | Input de quantidade vazia ou 0 mantém o botão de submissão desabilitado | **Aprovado** | `order_ticket_test.dart` (Test 3) |
| **AC06** | Total estimado em USD é recalculado dinamicamente com base no preço spot | **Aprovado** | `order_ticket_test.dart` (Test 4) |
| **AC07** | Presets percentuais (25%, 50%, 75%, MÁX) calculam sobre o saldo real | **Aprovado** | `order_ticket_test.dart` (Test 5) |
| **AC08** | Submissão da boleta navega para os fluxos canônicos das Sprints 22 e 23 | **Aprovado** | `order_ticket_test.dart` (Test 7) |

---

## 4. Testes e Qualidade

- **Testes Unitários e de Widgets da Sprint 28:**
  - Arquivo: [`test/features/trading/order_ticket_test.dart`](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/frontend/test/features/trading/order_ticket_test.dart).
  - Resultado: **7/7 testes aprovados (100%)**.
- **Testes da Trading Shell (Sprint 27):**
  - Arquivo: [`test/features/trading/trading_shell_test.dart`](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/frontend/test/features/trading/trading_shell_test.dart).
  - Resultado: **6/6 testes aprovados (100%)**.
- **Regressão Global:**
  - Total de testes no front-end: **282/282 testes aprovados (100% de sucesso)**.
- **Análise Estática:**
  - `flutter analyze`: **0 issues encontradas**.
- **Build de Produção Web:**
  - `flutter build web --release`: **Compilação limpa concluída com sucesso**.

---

## 5. Arquivos Modificados e Criados

- [`frontend/lib/features/trading/widgets/order_ticket_panel.dart`](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/frontend/lib/features/trading/widgets/order_ticket_panel.dart): Componente desacoplado e completo da boleta de negociação spot.
- [`frontend/lib/features/trading/trading_shell_page.dart`](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/frontend/lib/features/trading/trading_shell_page.dart): Refatorado para integrar `OrderTicketPanel`.
- [`frontend/test/features/trading/order_ticket_test.dart`](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/frontend/test/features/trading/order_ticket_test.dart): Nova suíte de testes de TDD para garantia de zero chamadas de API em Limit/Stop e validação da boleta a mercado.

# Sprint 23 — Sell flow

> **Status:** Concluído  
> **Data:** 26/10/2026  
> **Objetivo:** T04 — Fluxo completo de venda de tokens (DTC) no marketplace com máquina de estados de 5 etapas simétrica ao Buy: Formulário (Input) → Pré-visualização (Preview) → Confirmação (Confirming) → Resultado (Success / Error).

---

## 1. Resumo Executivo & Escopo (T04)

O **Sprint 23** implementou o fluxo completo de **Venda de Ativos (Sell Flow)** da DAI Chain, mantendo rigorosa simetria arquitetural com o fluxo de compra (Sprint 22 • T03/T05), ao mesmo tempo em que introduz regras específicas de liquidação:
1. **Validação de Saldo Disponível:** O formulário valida em tempo real se o usuário possui saldo suficiente de DTC para liquidação, exibindo alertas visuais imediatos e desabilitando o botão de avanço caso o valor digitado exceda o disponível.
2. **Presets em Percentual da Carteira:** Botões rápidos de percentual (`25%`, `50%`, `75%`, `MÁX / 100%`) que calculam dinamicamente a fração exata do saldo disponível.
3. **Cálculo Reativo em Tempo Real:** Estimativa automática da receita bruta em USD (`quantidade * cotação unitária`).
4. **Resumo Discriminado e Transparência:** Pré-visualização detalhada com preço bloqueado, isenção de taxas de negociação Dyson no ambiente laboratorial, impacto de spread estimado, carteira de origem e receita total a receber em USD.
5. **Diferenciação Visual Intuitiva:** Paleta com acentos em âmbar/laranja neon (`Colors.orangeAccent` / `DaiChainColors.gold`), diferenciando claramente a operação de venda (desinvestimento/saída) da operação de compra (verde esmeralda / entrada).
6. **Selo de Honestidade Permanente (AC D04):** O `LabMockBadge` permanece visível em todos os estados da tela.

---

## 2. Análise Técnica: Endpoint de Venda

No backend Orquestrador C# ([`Orquestrador/Controllers/MarketplaceController.cs`](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/Orquestrador/Controllers/MarketplaceController.cs#L92-L104)), o endpoint de venda é simétrico ao de compra:
- **`POST /Marketplace/sell`**: Anotado com `[Authorize]` (JWT obrigatório) e recebendo payload JSON:
  ```json
  {
    "walletAddress": "0x71C634C2447934366130ef50c1E21980327f3B29",
    "amount": 100.0
  }
  ```
- **Execução:** O `MarketplaceService` executa a liquidação deduzindo o saldo de DTC da carteira do usuário e creditando o valor fiduciário em USD no laboratório.

---

## 3. Máquina de Estados do Fluxo de Venda (`SellStep`)

O fluxo de venda é orquestrado de forma determinística pela máquina de estados `SellStep`:

```mermaid
stateDiagram-v2
    [*] --> Input: Iniciar Venda (/trade/sell)
    Input --> Preview: Validar Quantidade (> 0 e <= Saldo) e Clicar Revisar Venda
    Preview --> Input: Voltar / Editar Quantidade
    Preview --> Confirming: Clicar Confirmar Venda
    Confirming --> Success: POST /Marketplace/sell OK (200) + txHash retornado
    Confirming --> Error: Erro HTTP (400 Saldo/500/Timeout)
    Error --> Input: Tentar Novamente / Corrigir
    Success --> [*]: Concluir / Nova Venda ou Voltar para Carteira
```

### 3.1 Etapas
1. **`SellStep.input`**:
   - Campo para digitação de quantidade em DTC com formatação decimal.
   - Alerta visual caso o montante exceda o saldo disponível (`sell_insufficient_balance_warning`).
   - Chips rápidos de percentual do saldo (`25%`, `50%`, `75%`, `MÁX`).
   - Cálculo automático da receita estimada em USD.
   - Botão **Revisar Venda** habilitado somente se `amount > 0` e `amount <= availableBalance`.

2. **`SellStep.preview`**:
   - Resumo discriminado: Ativo a vender (`100.00 DTC`), Preço unitário (`$ 1.5000`), Subtotal bruto (`$ 150.00`), Taxa de negociação (`Isento - Lab`), Carteira de origem e Total estimado a receber (`$ 150.00`).
   - Botão **Editar** (retorna para o passo 1) e botão **Confirmar Venda**.

3. **`SellStep.confirming`**:
   - Trava contra submissão dupla (*duplicate submit lock*).
   - Indicador de carregamento em cor laranja e mensagem de liquidação no nó.

4. **`SellStep.success`**:
   - Ícone de verificação verde esmeralda.
   - Hash da transação com formatação compacta (`0xabcdef...cdef12`) e botão para copiar com um clique para a área de transferência.
   - Disparo automático de notificação local para o inbox (`notifyTrade(..., type: 'sell')`).
   - Atualização de saldos do portfólio.
   - Botões de **Nova Venda** e **Ver na Carteira** (`/wallet`).

5. **`SellStep.error`**:
   - Card com detalhe do erro retornado pela API ou validação de saldo.
   - Botão **Tentar Novamente** que preserva o contexto e retorna para edição.

---

## 4. Componentes Criados & Arquitetura

### 4.1 Modelos de Domínio: `TradeModels`
Arquivo: [`lib/domain/trade/trade_models.dart`](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/frontend/lib/domain/trade/trade_models.dart)
- Adição da propriedade `side` (`'buy'` ou `'sell'`) aos modelos `TradePreview` e `TradeResult`.
- Getters utilitários `bool get isSell => side == 'sell';` e `bool get isBuy => side == 'buy';`.

### 4.2 Repositório e StateNotifier: `TradeRepository`
Arquivo: [`lib/data/repositories/trade_repository.dart`](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/frontend/lib/data/repositories/trade_repository.dart)
- `calculateSellPreview(...)`: Valida montante (> 0), verifica se não excede `availableBalance`, computa receita em USD e gera `TradePreview(side: 'sell')`.
- `executeSell(...)`: Chama `POST /Marketplace/sell`, captura `txHash` ou gera hash determinístico de laboratório, e retorna `TradeResult(side: 'sell')`.
- `SellNotifier`: Controlador Riverpod gerenciando o estado `SellState` e as transições (`setAmount`, `setPair`, `setAvailableBalance`, `setPresetPercentage`, `generatePreview`, `backToInput`, `confirmSell`, `reset`).
- `sellStateProvider`: Provedor Riverpod sincronizado com cotação de mercado e saldo da carteira.

### 4.3 Interface do Usuário: `SellPage`
Arquivo: [`lib/features/trade/sell_page.dart`](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/frontend/lib/features/trade/sell_page.dart)
- Formulário com presets percentuais, validação de saldo, cards translúcidos Glassmorphism, badge `LabMockBadge` e feedback tátil.

### 4.4 Roteamento Oficial: `AppRouter`
Arquivo: [`lib/app/router.dart`](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/frontend/lib/app/router.dart)
- Rota `/trade/sell` configurada para instanciar `SellPage` com query params opcionais (`pair`, `amount`).

---

## 5. Testes Automatizados (TDD & Cobertura)

### 5.1 Testes Unitários de Repositório (`trade_repository_test.dart`)
Arquivo: [`test/data/repositories/trade_repository_test.dart`](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/frontend/test/data/repositories/trade_repository_test.dart)
- `calculateSellPreview calcula subtotal, isenção de taxas e total com precisão (T04/T05)`
- `calculateSellPreview lança ArgumentError se amount <= 0`
- `calculateSellPreview lança ArgumentError se amount exceder o saldo disponível`
- `executeSell chama POST /Marketplace/sell com JWT e retorna TradeResult de sucesso (T04)`
- `executeSell propaga erro em caso de falha da API (400 ou 500)`
- `SellNotifier gerencia ciclo completo da máquina de estados (Input → Preview → Success)`
- `SellNotifier bloqueia preview se amount ultrapassar saldo disponível`
- `SellNotifier transiciona para SellStep.error quando a API falha`

### 5.2 Testes de Interface & Widgets (`sell_page_test.dart`)
Arquivo: [`test/features/trade/sell_page_test.dart`](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/frontend/test/features/trade/sell_page_test.dart)
- `SellPage renderiza título, informações da carteira e LabMockBadge (AC D04)`
- `Digitação de quantidade recalcula total estimado em USD e habilita botão`
- `Quantidade acima do saldo disponível exibe aviso e bloqueia botão`
- `Clique em presets de percentual (50% e MÁX) preenche a quantidade proporcional`
- `Fluxo completo: Input → Preview → Confirmar → Sucesso com Hash da transação (T04/T05)`
- `Preview permite voltar e editar quantidade`
- `Falha na API transiciona para SellStep.error com botão Tentar Novamente`

**Resultado da Suíte:**
- 235 / 235 testes passando com 100% de sucesso.
- 0 advertências ou erros no `flutter analyze`.

---

## 6. Critérios de Aceitação Verificados

| Critério | Status | Detalhes |
|---|---|---|
| **T04** Sell Flow | ✅ Aprovado | Formulário de venda simétrico ao buy com 5 estados determinísticos. |
| **Integração Sell** | ✅ Aprovado | `POST /Marketplace/sell` integrado com Bearer JWT. |
| **Validação de Saldo** | ✅ Aprovado | Bloqueio automático e feedback visual se o valor exceder o saldo disponível. |
| **Presets de Saldo** | ✅ Aprovado | 25%, 50%, 75% e MÁX calculados sobre o saldo real. |
| **Visual Distinto** | ✅ Aprovado | Acentos em âmbar/laranja neon diferenciando de compra. |
| **Honestidade D04** | ✅ Aprovado | `LabMockBadge` visível em todos os estados. |
| **Zero Linter Warnings** | ✅ Aprovado | `flutter analyze` com 0 apontamentos. |
| **Web Release** | ✅ Aprovado | Compilação para produção web validada. |

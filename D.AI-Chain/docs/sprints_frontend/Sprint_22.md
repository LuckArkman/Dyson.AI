# Sprint 22 — Buy flow (preview → confirm → result)

> **Status:** Concluído  
> **Data:** 26/10/2026  
> **Objetivo:** T03/T05 — Fluxo completo de compra de tokens (DTC) no marketplace com máquina de estados de 5 etapas: Formulário (Input) → Pré-visualização (Preview) → Confirmação (Confirming) → Resultado (Success / Error).

---

## 1. Decisão Técnica: Endpoint Canônico de Compra (Decisão 1)

Durante a fase de análise de contratos de API entre os serviços existentes, foram avaliadas as rotas do backend Orquestrador C# e do frontend legado React:
- **`Token/purchase`**: Não existe em nenhum controller do Orquestrador C# (`TokenController.cs` ou similar não possuem essa rota).
- **`POST /Marketplace/buy`**: Endpoint canônico existente em [`Orquestrador/Controllers/MarketplaceController.cs`](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/Orquestrador/Controllers/MarketplaceController.cs#L87-L135), anotado com `[Authorize]` (JWT obrigatório) e recebendo payload JSON:
  ```json
  {
    "walletAddress": "0x71C634C2447934366130ef50c1E21980327f3B29",
    "amount": 100.0
  }
  ```
  Ele executa a liquidação contra o `MarketplaceService`, deduzindo saldo do marketplace e creditando a carteira do usuário.

**Decisão Oficial:**  
O endpoint canônico definitivo adotado no Flutter Web e no ecossistema DAI Chain é **`POST /Marketplace/buy`** (e seu par de venda **`POST /Marketplace/sell`**).

---

## 2. Máquina de Estados do Fluxo de Compra (T03/T05)

O fluxo de compra é orquestrado de forma determinística pela máquina de estados `BuyStep`:

```mermaid
stateDiagram-v2
    [*] --> Input: Iniciar Compra (/trade/buy)
    Input --> Preview: Validar Quantidade (> 0) e Clicar Pré-visualizar
    Preview --> Input: Voltar / Editar Quantidade
    Preview --> Confirming: Clicar Confirmar Compra
    Confirming --> Success: POST /Marketplace/buy OK (200) + txHash retornado
    Confirming --> Error: Erro HTTP (400 Saldo/500/Timeout)
    Error --> Input: Tentar Novamente / Corrigir
    Success --> [*]: Concluir / Voltar para Carteira ou Trade
```

### 2.1 Estados (`BuyStep`)
1. **`BuyStep.input`**:
   - Campo para digitação de quantidade em DTC com formatação decimal.
   - Presets de valor rápido em chips clicáveis (`+25`, `+50`, `+100`, `+250`, `+500`).
   - Cálculo reativo em tempo real do total estimado em USD (`quantidade * cotação`).
   - Exibição do endereço da carteira conectada e saldo atual disponível.
   - Botão **Avançar para Pré-visualização** habilitado apenas para montantes válidos (`amount > 0`).

2. **`BuyStep.preview`**:
   - Resumo discriminado: Ativo a receber (`100.00 DTC`), Preço unitário (`$ 1.45 / DTC`), Subtotal (`$ 145.00`), Taxa de rede (`$ 0.00 - Isento`) e Total a pagar (`$ 145.00`).
   - Endereço de destino e modo de execução.
   - Badge transparente **Lab / Mock** (AC D04).
   - Botão secundário **Voltar e Editar** e botão primário em destaque **Confirmar Compra**.

3. **`BuyStep.confirming`**:
   - Trava de submissão dupla (*duplicate submit lock*).
   - Indicador de progresso circular neon e mensagem de processamento no nó/orquestrador.

4. **`BuyStep.success`**:
   - Ícone de sucesso verde esmeralda.
   - Hash da transação com formatação compacta (`0xabcdef...cdef12`) e botão de cópia com um clique para a área de transferência.
   - Disparo automático de notificação local no inbox (`notifyTrade(...)`).
   - Botão para **Nova Compra** e atalho para o **Histórico de Transações** (`/history`).

5. **`BuyStep.error`**:
   - Card de erro vermelho escuro translúcido com mensagem amigável e detalhamento técnico sanear (ex: saldo insuficiente no orquestrador).
   - Botão **Tentar Novamente** que preserva os dados digitados e retorna para a etapa de input.

---

## 3. Componentes Criados & Arquitetura

### 3.1 Cliente HTTP e Orquestrador API
Arquivo: [`lib/data/network/orquestrador_api.dart`](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/frontend/lib/data/network/orquestrador_api.dart)
- `buyMarketplaceDtc({required String walletAddress, required num amount})`: Executa `POST /Marketplace/buy` enviando JWT Bearer no cabeçalho `Authorization`.
- `sellMarketplaceDtc({required String walletAddress, required num amount})`: Executa `POST /Marketplace/sell`.

### 3.2 Modelos de Domínio: `TradeModels`
Arquivo: [`lib/domain/trade/trade_models.dart`](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/frontend/lib/domain/trade/trade_models.dart)
- `TradePreview`: Modelo imutável contendo par, quantidade, preço unitário, subtotal, taxa (zero no marketplace), total a pagar, estimativa de tempo e endereço do destinatário.
- `TradeResult`: Snapshot de conclusão contendo hash on-chain/orquestrador, status (`isSuccess`), timestamp, formatadores `shortTxHash` e `formattedTotal`.

### 3.3 Repositório e StateNotifier: `TradeRepository`
Arquivo: [`lib/data/repositories/trade_repository.dart`](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/frontend/lib/data/repositories/trade_repository.dart)
- `calculateBuyPreview(...)`: Valida montante e computa resumo financeiro com isenção de taxas Dyson.
- `executeBuy(...)`: Dispara requisição com token de autenticação, captura `txHash` ou aciona fallback determinístico do laboratório com chave de hash única. Emite notificação local para a central de alertas do usuário.
- `BuyNotifier`: Controlador Riverpod gerenciando o estado `BuyState` e as transições de etapa (`setPair`, `setAmount`, `proceedToPreview`, `backToInput`, `confirmBuy`, `reset`).

### 3.4 Interface do Usuário: `BuyPage`
Arquivo: [`lib/features/trade/buy_page.dart`](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/frontend/lib/features/trade/buy_page.dart)
- Formulário com validação de input, chips rápidos (+25, +50, +100, +250, +500) e cálculo reativo de cotação.
- Cards em Glassmorphism responsivo para Desktop e Mobile.
- Selo de honestidade `LabMockBadge` visível em todo o ciclo de vida.
- Tratamento de erro com recuperação de estado.
- Rota configurada em [`lib/app/router.dart`](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/frontend/lib/app/router.dart) como `/trade/buy` com suporte a query params (`?pair=DTC/USD&amount=100`).

---

## 4. Testes Automatizados (TDD & Cobertura)

### 4.1 Testes Unitários de Repositório (`trade_repository_test.dart`)
Arquivo: [`test/data/repositories/trade_repository_test.dart`](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/frontend/test/data/repositories/trade_repository_test.dart)
- `calculateBuyPreview calcula subtotal, isenção de taxas e total com precisão (T05)`: Valida subtotal e total com taxa $0.00.
- `calculateBuyPreview lança ArgumentError se amount <= 0`: Garante blindagem contra montantes inválidos.
- `executeBuy chama POST /Marketplace/buy com JWT e retorna TradeResult de sucesso (T03)`: Valida serialização, headers de autenticação e retorno do hash.
- `executeBuy propaga erro em caso de falha da API (400 ou 500)`: Valida tratamento de erros e exceções HTTP.
- `BuyNotifier gerencia ciclo completo da máquina de estados (Input → Preview → Success)`: Valida fluxo da state machine.
- `BuyNotifier transiciona para BuyStep.error quando a API falha`: Garante recuperação segura em falha.

### 4.2 Testes de Interface & Widgets (`buy_page_test.dart`)
Arquivo: [`test/features/trade/buy_page_test.dart`](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/frontend/test/features/trade/buy_page_test.dart)
- `BuyPage renderiza título, informações da carteira e LabMockBadge (AC D04)`
- `Digitação de quantidade recalcula total estimado em USD e habilita botão`
- `Clique em presets de quantidade (+50 DTC) preenche o input`
- `Fluxo completo: Input → Preview → Confirmar → Sucesso com Hash da transação (T03/T05)`
- `Preview permite voltar e editar quantidade`
- `Falha na API transiciona para BuyStep.error com botão Tentar Novamente`

**Resultado da Suíte de Testes:**
- 220 / 220 testes passando com 100% de sucesso.
- 0 advertências ou erros no `flutter analyze`.

---

## 5. Critérios de Aceitação Verificados

| Critério | Status | Detalhes |
|---|---|---|
| **T03/T05** Buy Flow | ✅ Aprovado | Input, preview, confirmação e resultado implementados com precisão matemática. |
| **Endpoint Canônico** | ✅ Aprovado | `POST /Marketplace/buy` formalizado como endpoint oficial. |
| **State Machine** | ✅ Aprovado | `BuyStep` com 5 etapas claras e reversibilidade para edição. |
| **JWT no Lab** | ✅ Aprovado | OrquestradorApi envia Bearer JWT nas requisições do marketplace. |
| **Visual Claro** | ✅ Aprovado | Telas de confirmação discriminadas, copy txHash e glassmorphism refinado. |
| **Honestidade D04** | ✅ Aprovado | `LabMockBadge` visível em todos os estados do fluxo. |
| **Zero Linter Warnings** | ✅ Aprovado | `flutter analyze` limpo. |
| **Web Release** | ✅ Aprovado | `flutter build web --release` compilado com sucesso. |

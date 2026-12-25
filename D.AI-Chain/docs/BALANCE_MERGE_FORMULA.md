# Especificação Técnica: Fórmula de Merge de Saldos e Portfólio (W03)

**Documento:** `BALANCE_MERGE_FORMULA.md`  
**Módulo:** `D.AI-Chain/frontend` (Web3 / Portfolio & Balance Engine)  
**Sprint de Entrega:** Sprint 13 — Saldo e portfolio  
**Autor:** Antigravity Agent • Dyson.AI  
**Status:** Aprovado e Homologado  

---

## 1. Contexto e Motivação

Em aplicações descentralizadas (DApps) e carteiras Web3, existe uma latência inerente entre o momento em que o usuário assina/submete uma transação (`POST /Transaction/send` ou via nó EVM) e o momento em que ela é efetivamente incluída em um bloco minerado e indexada pelo backend proxy.

Se a interface gráfica exibir apenas o saldo retornado pelo nó ou backend remoto (`baseCents`), o usuário:
1. Sofre com a falsa ilusão de que o envio não foi disparado, podendo clicar repetidamente em "Enviar" (*double-spend acidental induzido por UX*).
2. Tenta transferir valores que já estão comprometidos em voo, gerando erros crípticos de *nonce* ou *insufficient funds*.

Para resolver isso de forma determinística, a DAI Chain adota o modelo de **Merge de Saldos com Dedução de Pendências em Voo**, portado do motor da carteira móvel (`WalletBalance`) e refinado para o frontend Flutter Web.

---

## 2. Princípio Fundamental: Aritmética de Centavos Inteiros (`AmountCents`)

Para eliminar vulnerabilidades decorrentes de erros de ponto flutuante IEEE-754 (como `0.1 + 0.2 = 0.30000000000000004`), todos os cálculos monetários de saldos e transações no cliente operam em **centavos inteiros** (`int64` / Dart `int`).

### 2.1 Funções Canônicas
- `parseToCents(dynamic raw)`: Converte números, inteiros ou strings decimais pontuadas/virguladas em centavos inteiros (`10.50` -> `1050`).
- `formatFromCents(int cents, {String? symbol})`: Produz formatação localizada para o padrão brasileiro (`pt-BR`), ex: `DTC 1.050,00`.
- `toCanonical(int cents)`: Gera formato decimal com ponto para serialização de contratos e APIs (`10.50`).

---

## 3. Modelo Matemático da Fórmula de Merge

Para cada ativo $a \in \text{Assets}$, o saldo disponível para o usuário é definido pela equação:

$$\text{AvailableCents}_a = \max\left(0, \text{BaseCents}_a - \text{CommittedOutgoingCents}_a\right)$$

Onde:
- **$\text{BaseCents}_a$**: Saldo confirmado indexado pela fonte de verdade remota (Orquestrador Proxy ou Nó RPC on-chain).
- **$\text{CommittedOutgoingCents}_a$**: Somatório de todas as saídas de fundos submetidas e ainda não confirmadas (transações em voo / pendências em cache local).
- **$\text{PendingIncomingCents}_a$**: Somatório de recebimentos previstos aguardando mineração (exibidos como informativos e sombreados, mas **não** acrescidos ao saldo disponível para evitar que fundos não liquidados sejam gastos antes do tempo).

### 3.1 Total Consolidado do Portfólio (Ativo Nativo)
O total consolidado exibido no card principal é a soma dos saldos disponíveis de todos os ativos nativos ou normalizados na unidade base:

$$\text{TotalAvailable} = \sum_{a \in \text{NativeAssets}} \text{AvailableCents}_a$$

---

## 4. Estratégia Dual-Source e Ordem de Precedência

O repositório `BalanceRepository` implementa tolerância a falhas através de uma estratégia *Dual-Source* documentada:

```mermaid
flowchart TD
    A[Início: fetchPortfolio] --> B{Orquestrador Online?}
    B -- Sim (200 OK) --> C[Parse payload /Wallet/balance]
    C --> D[Aplica Fórmula de Merge com Pendências Locais]
    D --> E[Retorna PortfolioState: source = 'orchestrator']
    
    B -- Falha / Timeout (5xx / 4xx) --> F[Registra Warning no AppLogger]
    F --> G{Leitura On-Chain RPC disponível?}
    G -- Sim --> H[Lê eth_getBalance e contratos ERC20]
    H --> D
    G -- Indisponível --> I[Gera Fallback Seguro: Ativos Zerados Padrão]
    I --> D
    I --> J[Retorna PortfolioState: source = 'fallback_zero']
```

### 4.1 Precedência das Fontes
1. **Fonte Primária (Orquestrador Proxy — `POST /Wallet/balance`):**
   - Retorna múltiplos ativos indexados em lote (`DTC`, `ETH`, `USDT`, `USDC`).
   - Latência otimizada por cache e réplicas MongoDB.
2. **Fonte Secundária (On-Chain RPC — Chain ID `0xAE7`):**
   - Ativada em caso de erro 5xx, timeout ou queda temporária do Orquestrador.
   - Consulta `eth_getBalance` para o ativo nativo.
3. **Fallback Seguro Local (`fallback_zero`):**
   - Em caso de falha de ambas as fontes de rede, o cliente nunca quebra ou exibe tela cinza.
   - Retorna a lista de ativos estruturada com saldo zerado e emite alerta visual não obstrutivo no badge de status.

---

## 5. Ciclo de Vida de uma Pendência Local

1. **Submissão:** O usuário clica em enviar; antes de despachar a chamada HTTP, a UI invoca `BalanceRepository.recordCommittedOutgoing(symbol, amountCents)`. O saldo disponível cai instantaneamente na interface.
2. **Mineração / Liquidação:** Quando a transação é minerada ou o Orquestrador atualiza o saldo confirmado na próxima consulta, a UI invoca `BalanceRepository.clearCommittedOutgoing(symbol, amountCents)`.
3. **Rejeição / Reversão:** Se a transação falhar na submissão, a pendência é imediatamente descartada com `clearCommittedOutgoing(symbol)`.

---

## 6. Tratamento de Casos Extremos (Edge Cases)

| Cenário | Comportamento Esperado | Resultado |
|---|---|---|
| **Carteira Recém-Criada (Zero Ativos)** | JSON vazio ou sem ativos. | Exibe Empty State elegante: *"Carteira sem saldo ativo"* e valor `DTC 0,00`. |
| **Committed > Base (Overcommit Local)** | Saídas em voo excedem saldo base. | `max(0, base - committed)` garante que o saldo nunca fica negativo na UI. |
| **Parsing Decimal com Vírgula** | `"1.250,50"` ou `1250.5`. | Normalizado corretamente para `125050` centavos. |
| **Falha de Rede no Refresh** | Botão de atualizar clicado offline. | Notifier mantém estado anterior, desativa spinner e mantém dados consistentes. |

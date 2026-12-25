# Especificação Técnica: Mapeamento de Status de Transações API $\to$ UI (W08 / W09)

**Documento:** `TX_STATUS_MAPPING.md`  
**Módulo:** `D.AI-Chain/frontend` (Web3 / Transaction History & Detail Engine)  
**Sprint de Entrega:** Sprint 15 — Histórico e detalhe de tx  
**Autor:** Antigravity Agent • Dyson.AI  
**Status:** Aprovado e Homologado  

---

## 1. Visão Geral

Na arquitetura da rede DAI Chain (Chain ID `0xAE7`), as transações trafegam entre o cliente Flutter Web, a camada de orquestração (ASP.NET Core Orquestrador) e o nó descentralizado. O ciclo de vida de uma transferência transita por múltiplos estados (desde o rascunho local até a liquidação final on-chain com recibo emitido).

Para manter uma experiência de usuário (UX) coesa, intuitiva e acessível em dispositivos móveis e desktops, este documento estabelece a matriz canônica de correspondência entre os valores brutos recebidos dos endpoints `POST /Wallet/history` / `GET /Wallet/history` e a representação visual no componente [`StatusChip`](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/frontend/lib/ui/components/status_chip.dart).

---

## 2. Matriz Canônica de Mapeamento

| Status na API (Wire/Raw) | Enum no Front-end | Rótulo (Label pt-BR) | Cor Temática | Ícone Material | Categoria |
|---|---|---|---|---|---|
| `"settled"`, `"confirmed"`, `"success"`, `"completed"` | `TransactionStatus.settled` | **Liquidada** | `DaiChainColors.success` (`#10B981`) | `Icons.check_circle_rounded` | Terminal (Sucesso) |
| `"processing"`, `"pending"`, `"mining"`, `"in_flight"` | `TransactionStatus.processing` | **Em processamento** | `DaiChainColors.warning` (`#F59E0B`) | `Icons.sync_rounded` | Transiente (Em voo) |
| `"localAccepted"`, `"local_accepted"` | `TransactionStatus.localAccepted` | **Aceita localmente** | `DaiChainColors.goldSoft` (`#E6C687`) | `Icons.schedule_rounded` | Transiente (Local) |
| `"queuedForSync"`, `"queued"` | `TransactionStatus.queuedForSync` | **Aguardando sync** | `DaiChainColors.mist` (`#94A3B8`) | `Icons.cloud_upload_outlined` | Transiente (Fila) |
| `"rejected"`, `"failed"`, `"error"` | `TransactionStatus.rejected` | **Rejeitada** | `DaiChainColors.danger` (`#EF4444`) | `Icons.cancel_rounded` | Terminal (Falha) |
| `"expired"` | `TransactionStatus.expired` | **Expirada** | `DaiChainColors.mist` (`#94A3B8`) | `Icons.timer_off_outlined` | Terminal (Falha) |
| `"canceled"`, `"cancelled"` | `TransactionStatus.canceled` | **Cancelada** | `DaiChainColors.mist` (`#94A3B8`) | `Icons.block_rounded` | Terminal (Cancelamento) |
| `"draft"` / `null` | `TransactionStatus.draft` | **Rascunho** | `DaiChainColors.mist` (`#94A3B8`) | `Icons.edit_note_rounded` | Inicial |

---

## 3. Comportamento Semântico e Estados Terminais

A extensão [`TransactionStatusX`](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/frontend/lib/domain/tx/transaction_status.dart) provê métodos auxiliares essenciais para a interface:

1. **`isTerminal`:**
   - Retorna `true` se o status for `settled`, `rejected`, `expired` ou `canceled`.
   - Transações em estado terminal não requerem polling ativo e não alteram mais de estado.
2. **Parsing Tolerante (`TransactionStatusX.parse`):**
   - Imune a variações de maiúsculas/minúsculas (`SETTLED` $\to$ `settled`).
   - Tolera payloads legados de MongoDB sem o campo explícito de status, adotando `settled` por padrão para transações já persistidas.

---

## 4. Direcionalidade e Exibição de Valores

A classificação da direção da transação é calculada dinamicamente pelo [`HistoryRepository`](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/frontend/lib/data/repositories/history_repository.dart) em relação ao endereço ativo:

$$\text{isIncoming} = (\text{toAddress.toLowerCase()} == \text{walletAddress.toLowerCase()})$$

- **Transação Recebida (`PaymentDirection.incoming`):**
  - Ícone: Seta verde apontando para baixo (`Icons.arrow_downward_rounded`).
  - Valor: Destaque em verde com sinal positivo explícito: `+ DTC 150,00`.
  - Contraparte: Exibe o remetente (`De: 0x1234...5678`).
- **Transação Enviada (`PaymentDirection.outgoing`):**
  - Ícone: Seta âmbar apontando para cima (`Icons.arrow_upward_rounded`).
  - Valor: Destaque em branco com sinal negativo explícito: `- DTC 50,00`.
  - Contraparte: Exibe o destinatário (`Para: 0x9abc...def0`).

---

## 5. Especificação do Block Explorer Placeholder (W08/W09)

Para cada transação, a interface provê o link de rastreamento auditável on-chain:

```text
URL Padrão: https://explorer.daichain.dyson.ai/tx/{txHash}
```

- **Comportamento na UI ([`TxDetailPage`](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/frontend/lib/features/history/tx_detail_page.dart)):**
  - Exibe o hash completo com fonte monoespaçada e botão de cópia rápida (`tx_detail_copy_hash_button`).
  - Card dedicado com o link completo selecionável (`tx_detail_explorer_url_text`).
  - Botão de ação direta `Abrir no DAI Explorer` (`tx_detail_explorer_button`) que copia a URL para a área de transferência com SnackBar de confirmação.

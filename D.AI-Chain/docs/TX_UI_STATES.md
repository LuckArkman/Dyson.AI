# Especificação Técnica: Estados de Transação na Interface (W05 / W06)

**Documento:** `TX_UI_STATES.md`  
**Módulo:** `D.AI-Chain/frontend` (Web3 / Transaction & Transfer Engine)  
**Sprint de Entrega:** Sprint 14 — Enviar / Receber / QR  
**Autor:** Antigravity Agent • Dyson.AI  
**Status:** Aprovado e Homologado  

---

## 1. Visão Geral

Nas operações de transferência e recebimento de ativos digitais na DAI Chain, a interface gráfica do usuário (GUI) desempenha um papel crítico na mitigação de erros operacionais irreversíveis (envio para endereço incorreto, submissão acidental duplicada e confusão de taxas de rede).

Esta especificação define a máquina de estados, o mecanismo de **Duplicate Submit Lock**, a estratégia de **Idempotência por Chave Única**, o protocolo de URI `daichain://` e a matriz de tratamento de erros no cliente Web.

---

## 2. Máquina de Estados do Fluxo de Envio (Send Flow)

O fluxo de envio adota uma abordagem guiada em 2 etapas obrigatórias com confirmação explícita antes da propagação na rede:

```mermaid
stateDiagram-v2
    [*] --> Form: Acesso à rota /wallet/send
    Form --> Form: Validação local reativa (Destinatário EVM, Saldo, Taxa)
    Form --> Review: Clicar em "Continuar para Revisão" (Dados válidos)
    Review --> Form: Clicar em "Editar Dados" (Preserva estado)
    Review --> Submitting: Clicar em "Confirmar e Enviar" (Lock ativado)
    Submitting --> Submitting: Cliques repetidos bloqueados (Duplicate Submit Lock)
    Submitting --> Receipt: 200 OK da API (txHash gerado)
    Submitting --> Review: Erro 4xx/5xx (Exibe alerta, desfaz committed)
    Receipt --> Form: Clicar em "Novo Envio" (Formulário resetado)
    Receipt --> [*]: Clicar em "Ver Carteira" (Navega para /wallet)
```

### 2.1 Descrição dos Estados
| Estado | Descrição Técnica | Interações Permitidas |
|---|---|---|
| **`SendStep.form`** | Preenchimento de ativo, destinatário EVM, quantia e notas. | Selecionar ativo, digitar, colar endereço, usar saldo máximo (`send_max_button`). |
| **`SendStep.review`** | Resumo auditável com destaque de valores, taxa estimada e avisos de irreversibilidade. | Revisar parâmetros, voltar para edição (`send_back_button`), disparar envio (`send_confirm_button`). |
| **`isSubmitting = true`** | Estado transiente de envio de rede. | **Bloqueio total:** spinner de loading inline ativado, botões desabilitados (`onPressed: null`). |
| **`SendStep.receipt`** | Comprovante de liquidação contendo hash da transação (`txHash`) e status (`settled`). | Copiar hash com 1 clique, navegar para nova transferência ou retornar à carteira. |

---

## 3. Prevenção de Duplicidade: Duplicate Submit Lock & Idempotência

Para evitar que latência de rede ou múltiplos cliques rápidos do usuário provoquem chamadas duplicadas de débito:

### 3.1 Lock em Memória (`_isTransferring`)
- No momento do primeiro clique em `confirmSend()`, o `TransferRepository` ativa a trava booleana `_isTransferring = true`.
- Qualquer invocação subsequente enquanto o lock estiver ativo é rejeitada imediatamente com a exceção `duplicate_submit_locked`.
- O lock é liberado com segurança dentro do bloco `finally` ao término da requisição.

### 3.2 Cabeçalho `Idempotency-Key` (UUID v4)
- Ao avançar para o Passo 2 de Revisão, o cliente gera uma chave canônica UUID v4 através de `generateIdempotencyKey()`.
- Essa chave é enviada no cabeçalho HTTP:
  ```http
  POST /Wallet/transfer HTTP/1.1
  Host: orquestrador-api:8080
  Authorization: Bearer <JWT>
  Idempotency-Key: 325b6a18-b11c-49f3-87ee-925a7206f4b0
  Content-Type: application/json

  {
    "fromAddress": "0x71C634C2447934366130ef50c1E21980327f3B29",
    "toAddress": "0x4A6b9C1d8E8f1234567890abcdef1234567890ab",
    "amount": 100.50,
    "notes": "Pagamento de serviços"
  }
  ```
- O repositório armazena chaves processadas em um cache de idempotência (`_processedIdempotencyKeys`). Submissões com chave repetida são interceptadas antes do envio.

---

## 4. Integração com a Fórmula de Merge (`BalanceRepository`)

1. **Submissão:** Antes de despachar a chamada HTTP, o `TransferRepository` invoca:
   ```dart
   balanceRepository.recordCommittedOutgoing(symbol, amountCents);
   ```
   Isso abate imediatamente o saldo disponível na UI (`availableCents = max(0, base - committed)`), fornecendo feedback tátil imediato ao usuário.
2. **Falha na Requisição:** Se a API retornar erro HTTP (ex: 400 saldo insuficiente), o repositório desfaz a retenção:
   ```dart
   balanceRepository.clearCommittedOutgoing(symbol, amountCents);
   ```
   O saldo disponível é instantaneamente restaurado no cliente.
3. **Sucesso na Requisição:** A retenção permanece ativa até a mineração do bloco e o refresh automático do portfólio.

---

## 5. Protocolo de URI e QR Code de Recebimento (W06)

O módulo de recebimento gera QR Codes padronizados com o pacote `qr_flutter` e suporta deep links no esquema oficial da rede:

### 5.1 Especificação do Esquema de URI
- **URI Simples:** `daichain:<walletAddress>`
- **URI com Montante Dinâmico:** `daichain:<walletAddress>?amount=<canonicalAmount>&asset=<symbol>&notes=<memo>`
- **Exemplo:**
  ```text
  daichain:0x71C634C2447934366130ef50c1E21980327f3B29?amount=150.00&notes=Invoice%20104
  ```

### 5.2 Compatibilidade e Fallback
- O parser [`DaiChainUri`](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/frontend/lib/domain/wallet/transfer_models.dart) suporta leitura e parsing transparente de:
  - `daichain:<addr>`
  - `ethereum:<addr>` (padrão EIP-681)
  - `daichain://pay?address=<addr>&amount=<val>`
  - URLs de compartilhamento web: `https://daichain.dyson.ai/#/wallet/send?uri=...`

---

## 6. Matriz de Erros e Mensagens ao Usuário

| Código de Erro | Causa Raiz | Mensagem Exibida ao Usuário | Ação de Recuperação |
|---|---|---|---|
| `invalid_evm_address` | Endereço de destino não segue regex `^0x[a-fA-F0-9]{40}$`. | *"Endereço de destino EVM inválido (deve iniciar com 0x e conter 40 caracteres hexadecimais)."* | Usuário corrige o campo ou usa o botão "Colar". |
| `insufficient_balance` | Valor maior que o saldo disponível (`availableCents`). | *"Saldo insuficiente. Disponível: X DTC"* | Usuário ajusta o valor ou clica em "Saldo Máx". |
| `duplicate_submit_locked`| Tentativa de submissão simultânea em voo. | *"Uma transferência já está em processamento. Por favor, aguarde."* | Interface bloqueia o envio concorrente. |
| `http_400` / API error | Rejeição do backend ou falta de fundos on-chain. | Mensagem clara retornada pelo servidor (ex: *"Saldo insuficiente no nó"*). | Retenção em voo é cancelada; usuário pode tentar novamente. |
| `http_401` | Sessão expirada durante o preenchimento. | Redirecionamento automático com guarda para `/auth/login?from=/wallet/send`. | Usuário reautentica e é redirecionado de volta. |

# Relatório de Execução — Sprint 14: Enviar / Receber / QR (W05 / W06)

**Data:** 26 de Outubro de 2026  
**Status:** Concluído com Sucesso  
**Versão:** 1.0.0  
**Ambiente:** Lab / Homologação / Web3 Local  
**Objetivo do Plano:** `W05/W06` — Formulário de envio em 2 passos, duplicate submit lock, preview de taxas de rede, recebimento com QR Code dinâmico e URI `daichain://`.

---

## 1. Escopo Entregue

1. **Modelagem de Domínio e Validações EVM:**
   - [transfer_models.dart](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/frontend/lib/domain/wallet/transfer_models.dart):
     - Validação estrita de endereços EVM (`isValidEvmAddress`) com regex `^0x[a-fA-F0-9]{40}$`.
     - Gerador de chaves canônicas de idempotência UUID v4 (`generateIdempotencyKey`).
     - Protocolo de URI `daichain:<address>?amount=<canonical>&notes=<memo>` e URLs compartilháveis (`DaiChainUri`).
     - Modelos de requisição (`TransferRequest`), resultado (`TransferResult`) e máquina de estados (`SendState`, `SendStep`).
2. **Repositório de Transferências Anti-Duplicação:**
   - [transfer_repository.dart](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/frontend/lib/data/repositories/transfer_repository.dart):
     - **Duplicate Submit Lock:** Trava booleana `_isTransferring` que rejeita tentativas concorrentes de envio simultâneo (`duplicate_submit_locked`).
     - **Idempotência HTTP:** Envio obrigatório do cabeçalho `Idempotency-Key` e cache local de chaves processadas (`duplicate_idempotency_key`).
     - **Integração com Balance Engine:** Submissão imediata de `recordCommittedOutgoing` ao `BalanceRepository` para abater o saldo disponível em voo no cliente. Rollback automático (`clearCommittedOutgoing`) em caso de erro da API.
3. **Página de Envio Guiado em 2 Passos (W05):**
   - [send_page.dart](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/frontend/lib/features/wallet/send_page.dart) (`/wallet/send`):
     - **Passo 1 (Formulário):** Seletor de ativos com saldo disponível, endereço com botão "Colar", montante com botão "Saldo Máx", campo opcional de notas e preview de taxa de rede estimada (`~0.00021 DTC`, confirmação `< 2s`).
     - **Passo 2 (Revisão):** Resumo visual com destaque da quantia total, endereços de origem e destino, rede DAI Chain (Chain ID `0xAE7`), botões de voltar para edição e confirmação com bloqueio duplo clique.
     - **Passo 3 (Recibo / Feedback):** Comprovante com `txHash` clicável e copiável, status e botões para "Novo Envio" ou "Ver Carteira".
4. **Página de Recebimento com QR Code (W06):**
   - [receive_page.dart](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/frontend/lib/features/wallet/receive_page.dart) (`/wallet/receive`):
     - Renderização de QR Code vetorial de alta definição com `qr_flutter` (`QrImageView`).
     - Endereço público ativo em destaque com botão de cópia instantânea.
     - Painel expansível para solicitação de valor específico, atualizando dinamicamente o payload do QR code e da URI.
     - Botão "Copiar Link / URI de Pagamento" com URL compartilhável.
     - Disclaimers de segurança da rede DAI Chain (Chain ID `0xAE7`).
5. **Ações Rápidas na Carteira:**
   - [wallet_page.dart](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/frontend/lib/features/wallet/wallet_page.dart): Botões rápidos de ação `[ Enviar Cripto ]` e `[ Receber ]` integrados diretamente no card da carteira ativa.
6. **Documentação Técnica Formal:**
   - [TX_UI_STATES.md](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/docs/TX_UI_STATES.md): Especificação dos estados de transação na UI, duplicate submit lock, idempotência, precedência de merge e protocolo de URI.

---

## 2. Cobertura de Testes (TDD & Regressão)

Total de testes no projeto após a Sprint 14: **117 testes (100% PASS)**.

| Suíte de Teste | Arquivo | Testes | Status |
|---|---|:---:|:---:|
| **TransferModels Unit** | [transfer_models_test.dart](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/frontend/test/domain/wallet/transfer_models_test.dart) | 3 | PASS |
| **TransferRepository Unit** | [transfer_repository_test.dart](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/frontend/test/data/repositories/transfer_repository_test.dart) | 4 | PASS |
| **SendPage Widget** | [send_page_test.dart](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/frontend/test/features/wallet/send_page_test.dart) | 3 | PASS |
| **ReceivePage Widget** | [receive_page_test.dart](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/frontend/test/features/wallet/receive_page_test.dart) | 2 | PASS |
| **Demais Módulos (Auth, Shell, Profile, Wallet, EIP-191, Portfolio)** | Testes de regressão | 105 | PASS |
| **Total do Projeto** | — | **117** | **PASS** |

---

## 3. Critérios de Aceite (AC) Cumpridos

- [x] **AC-1:** Fluxo de envio em 2 passos (Dados $\to$ Revisão $\to$ Recibo) implementado e testado.
- [x] **AC-2:** Duplicate submit lock protege a API contra múltiplos cliques e chamadas concorrentes.
- [x] **AC-3:** Cabeçalho `Idempotency-Key` enviado em todas as transferências com UUID v4 único.
- [x] **AC-4:** Preview de taxa de rede estimado (`~0.00021 DTC`) exibido na tela de envio.
- [x] **AC-5:** Tela de recebimento renderiza QR Code via `qr_flutter` e suporta valor dinâmico na URI `daichain:`.
- [x] **AC-6:** Botão de compartilhar/copiar URL de recebimento funcional.
- [x] **AC-7:** Documentação técnica [TX_UI_STATES.md](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/docs/TX_UI_STATES.md) criada.

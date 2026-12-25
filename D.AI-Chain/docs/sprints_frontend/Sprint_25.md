# Sprint 25 — Trade Exception UX (Quote Expired, Insufficient Balance, User Reject)

## 1. Resumo Executivo

- **Objetivo:** Implementar tratamento completo de exceções e erros de negociação (T07+), mapeando códigos HTTP, erros de rede e respostas de negócio do Orquestrador/Marketplace em mensagens amigáveis em linguagem natural com ações contextuais de recuperação (retry / atualizar cotação).
- **Encerramento de Fase:** **Fecha oficialmente a Fase E (Negociação DTC)** do plano de 40 sprints do front-end Flutter Web.
- **Status:** **Concluída com Sucesso (100% de Aprovação).**
- **Métricas:**
  - `flutter analyze`: **0 issues** (clean code).
  - `flutter test`: **269/269 testes passando** (100% pass rate).
  - `flutter build web --release`: Compilação de produção concluída com sucesso em 53.5s.

---

## 2. Entregáveis Implementados

### 2.1 Mapeador Canônico de Exceções (`TradeErrorMapper`)
- **Arquivo:** [`lib/core/errors/trade_error_mapper.dart`](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/frontend/lib/core/errors/trade_error_mapper.dart)
- **Enum de Códigos (`TradeErrorCode`):**
  - `quoteExpired` (T07): Prévia de preço expirada (45s) para proteção contra slippage.
  - `insufficientBalance`: Saldo insuficiente na carteira para compra ou venda de DTC.
  - `userRejected`: Cancelamento voluntário da ordem pelo usuário.
  - `slippageExceeded`: Variação de preço acima da tolerância permitida.
  - `insufficientLiquidity`: Livro de ofertas sem liquidez suficiente para cobrir o volume solicitado.
  - `invalidAmount`: Quantidade nula, negativa ou inferior ao mínimo permitido.
  - `unauthorized`: Sessão JWT expirada ou inválida (HTTP 401).
  - `forbidden`: Carteira ou perfil sem permissão para transacionar no par (HTTP 403).
  - `rateLimit`: Excesso de ordens consecutivas em curto intervalo (HTTP 429).
  - `networkTimeout`: Esgotamento do timeout de requisição com o nó da rede (HTTP 408 / TimeoutException).
  - `connectionError`: Falha de socket ou nó do Orquestrador offline (:5001 / SocketException).
  - `nodeSyncing`: Nó da DAI Chain sincronizando novos blocos (HTTP 503).
  - `serverError`: Falha interna nos serviços do Orquestrador (HTTP 500).
  - `unknown`: Fallback seguro para qualquer exceção não prevista.

- **Entidade Rica (`TradeErrorInfo`):**
  - Severidade semântica (`TradeErrorSeverity`: `info`, `warning`, `error`).
  - Código identificador para depuração e tracking (ex: `[QUOTE_EXPIRED]`, `[INSUFFICIENT_BALANCE]`).
  - Título amigável em português.
  - Mensagem explicativa em linguagem natural, clara e sem jargões alarmistas.
  - Ação sugerida ao usuário (*"O que você pode fazer"*).
  - Botão de retry contextual (*"Atualizar Cotação"*, *"Tentar Novamente"*, *"Ajustar Quantidade"*).
  - Flags `isRetryable` e `isCancellation`.

### 2.2 Card Moderno de Exceção (`TradeErrorCard`)
- **Arquivo:** [`lib/features/trade/widgets/trade_error_card.dart`](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/frontend/lib/features/trade/widgets/trade_error_card.dart)
- Integrado nas telas de Compra (`BuyPage`) e Venda (`SellPage`).
- Apresenta:
  - Ícone de severidade proporcional (âmbar/ouro para warning, vermelho suave para erro, slate para info).
  - Badge em destaque com código de rastreamento `[ERROR_CODE]`.
  - Título geral da operação (*"Falha na Execução da Compra/Venda"*).
  - Subtítulo semântico com a causa diagnosticada.
  - Mensagem informativa clara.
  - Caixa de sugestão de ação orientada ao usuário.
  - Botão de ação primária contextualizada (ex: *"Atualizar Cotação"* que recalcula e renova a garantia de preço).
  - Botão secundário de retorno (*"Voltar / Editar"*).

### 2.3 UX de Cancelamento Não Alarmista (AC 8)
- **Feedback visual:** `TradeErrorFeedback.showCancellationToast(context)`.
- Quando o usuário cancela voluntariamente a ordem no preview de Compra ou Venda, o sistema exibe um Toast sutil em tons neutros (`DaiChainColors.slate`), com ícone informativo e mensagem pacífica:
  > *"Negociação cancelada pelo usuário. Nenhuma taxa foi cobrada."*
- Sem sons, sem flashes vermelhos e sem estado de erro no fluxo, retornando o usuário imediatamente para a edição do montante.

---

## 3. Tabela Canônica de Mapeamento de Erros da API

| Código | Severidade | HTTP Status | Causa Diagnosticada | Título Visual | Mensagem Amigável | Ação Sugerida | Ação de Retry |
|---|---|---|---|---|---|---|---|
| `quote_expired` | `warning` | 408 | Prévia > 45s ou flag `isExpired` | Cotação Expirada | O tempo limite da prévia de preço expirou para proteger sua ordem contra variações de mercado. | Atualize a cotação com o preço de mercado mais recente para continuar. | **Atualizar Cotação** |
| `insufficient_balance` | `warning` | 400 | Saldo menor que amount ou erro retornado pelo Orquestrador | Saldo Insuficiente | Você não possui saldo disponível suficiente para liquidar esta operação no momento. | Reduza a quantidade negociada ou adicione fundos à sua carteira antes de tentar novamente. | **Ajustar Quantidade** |
| `user_rejected` | `info` | — | Cancelamento voluntário no preview | Operação Cancelada | A ordem de negociação foi cancelada pelo usuário. | Você pode iniciar uma nova negociação quando desejar. | — |
| `slippage_exceeded` | `warning` | 422 | Desvio de preço de mercado durante envio da ordem | Variação de Preço (Slippage) | O preço de mercado variou além da margem de tolerância estimada durante a execução. | Revise a cotação atual e tente executar novamente com a nova precificação. | **Recalcular e Tentar** |
| `insufficient_liquidity` | `warning` | 400 | Livro de ofertas vazio ou volume insuficiente | Liquidez Insuficiente no Nó | Não há ofertas suficientes no livro de ordens para liquidar o montante solicitado. | Tente negociar um montante menor ou aguarde a reposição de liquidez pelos formadores de mercado. | **Tentar com Menor Valor** |
| `invalid_amount` | `warning` | 400 | Amount <= 0 ou formato não numérico | Quantidade Inválida | A quantidade informada é inválida ou inferior ao limite mínimo permitido. | Digite um valor positivo válido para prosseguir com a ordem. | **Corrigir Quantidade** |
| `unauthorized` | `error` | 401 | JWT ausente ou expirado | Sessão Não Autorizada | Sua sessão de acesso expirou ou o token JWT não possui permissão para executar negociações. | Faça login novamente na sua conta para reestabelecer as permissões de negociação. | **Fazer Login** |
| `forbidden` | `error` | 403 | Permissão negada para o par | Acesso Negado | Sua carteira ou perfil não possui autorização para operar neste par de negociação. | Verifique as permissões de sua carteira ou contate os administradores da rede. | **Verificar Permissões** |
| `rate_limit` | `warning` | 429 | Muitas requisições sequenciais | Muitas Requisições | Detectamos muitas ordens consecutivas em curto intervalo de tempo. | Aguarde alguns segundos antes de submeter uma nova negociação. | **Aguardar e Tentar** |
| `timeout` | `error` | 408 | Timeout na requisição HTTP | Tempo Limite Esgotado | O nó de negociação demorou mais que o esperado para responder à solicitação. | Verifique sua conexão e consulte seu histórico para confirmar se a transação foi enviada. | **Tentar Novamente** |
| `connection_error` | `error` | — | SocketException / nó offline (:5001) | Falha de Conexão com o Nó | Não foi possível estabelecer contato com a API do Orquestrador da DAI Chain (:5001). | Verifique se o nó local está em execução e se sua conexão com a rede está ativa. | **Reconectar** |
| `node_syncing` | `warning` | 503 | Nó sincronizando blocos | Nó em Sincronização | O nó da DAI Chain está sincronizando novos blocos e não pode processar ordens no momento. | Aguarde a conclusão da sincronização do bloco atual e tente novamente. | **Verificar Status** |
| `server_error` | `error` | 500 | Erro interno não tratado no backend | Instabilidade no Servidor | Ocorreu uma falha interna nos serviços do Orquestrador ao processar sua ordem. | Tente novamente em instantes. Nenhuma taxa ou débito foi efetuado na sua conta. | **Tentar Novamente** |
| `unknown_error` | `error` | — | Exceção genérica / não catalogada | Falha na Negociação | Não foi possível concluir a ordem devido a um erro inesperado no sistema. | Verifique os dados da sua ordem e tente novamente em instantes. | **Tentar Novamente** |

---

## 4. Testes e Validação (TDD)

### 4.1 Testes Unitários de Exceções (`trade_error_mapper_test.dart`)
- **17 testes implementados:**
  - Verificação de cobertura de 100% dos 14 códigos do catálogo.
  - Mapeamento de expiração de cotação via objeto `TradePreview`.
  - Mapeamento por texto de mensagens em linguagem natural (C# `InvalidOperationException("Saldo insuficiente de DTC...")`).
  - Mapeamento por status code HTTP (`ApiException`: 400, 401, 403, 408, 422, 429, 500, 503).
  - Mapeamento de exceções de plataforma e Dart (`TimeoutException`, `SocketException`, `ArgumentError`).
  - Fallback seguro para tipos desconhecidos (`unknown`).
  - Testes de widget para `showCancellationToast` e `showFeedback` com ação de retry.

### 4.2 Testes de Integração UX (`trade_exception_ux_test.dart`)
- **5 testes implementados:**
  - `BuyPage`: Cancelamento voluntário no preview dispara toast sutil e reseta formulário.
  - `SellPage`: Cancelamento voluntário no preview dispara toast neutro e reseta formulário.
  - `SellPage`: Quantidade superior ao saldo disponível bloqueia botão e exibe aviso semântico.
  - `TradeErrorCard`: Renderização para `quoteExpired` com badge, título e botão *"Atualizar Cotação"*.
  - `TradeErrorCard`: Renderização para `slippageExceeded` com badge, título e botão *"Recalcular e Tentar"*.

### 4.3 Total de Testes do Projeto
- **269/269 testes aprovados (100% pass rate).**

---

## 5. Fechamento da Fase E (Negociação DTC)

Com a conclusão da Sprint 25, a **Fase E (Sprints 21 a 25)** está formalmente **encerrada e entregue**:
1. **Sprint 21:** Hub de Mercados, Tickers DTC/USD e Busca.
2. **Sprint 22:** Fluxo Completo de Compra (Input → Preview → Confirm → Sucesso com Hash).
3. **Sprint 23:** Fluxo Completo de Venda (Seleção rápida 25/50/MAX → Preview → Confirm → Sucesso).
4. **Sprint 24:** Histórico de Negociações DTC, Filtros de Status/Tipo e Modal de Detalhes com Notas de Carteira.
5. **Sprint 25:** Tratamento de Exceções UX, Mapeamento Canônico de Erros, Toast Não Alarmista e Renovação de Cotação.

**Próxima Etapa:** Fase F — Pesquisa e Expansão: Forex, DEX, Staking (Sprints 26 a 30).

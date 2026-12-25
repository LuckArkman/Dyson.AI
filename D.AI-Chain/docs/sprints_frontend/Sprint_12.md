# Sprint 12 — Provedor externo (WalletConnect / injected) — spike

## 1. Objetivo Executivo
Executar o spike técnico de viabilidade para conectar provedores externos de carteira Web3 no Flutter Web (MetaMask, Rabby, Brave via Injected Provider EIP-1193 e WalletConnect v2), implementar PoC de assinatura de mensagens criptográficas (EIP-191), formalizar a decisão de arquitetura em ADR com diretriz Go/No-Go e estabelecer controle por Feature Flagging garantindo que a aplicação opere com estabilidade com a flag ativada ou desativada.

---

## 2. Decisão de Arquitetura (ADR Resumo)
Conforme documentado integralmente em [`docs/ADR_WALLET_CONNECT_WEB.md`](../ADR_WALLET_CONNECT_WEB.md):

1. **Injected Provider (MetaMask / Rabby / Brave): GO (Aprovado)**
   - Integração direta baseada no padrão EIP-1193 (`window.ethereum`).
   - Comunicação cliente-extensão com zero latência e sem dependências de infraestrutura proprietária ou servidores de relay de terceiros.
   - PoC de assinatura de mensagens arbitrárias via `personal_sign` validada com sucesso, mantendo as chaves privadas estritamente isoladas no software da extensão.
2. **WalletConnect v2 Cloud Relay: NO-GO (Adiado)**
   - Adiado devido à incompatibilidade dos SDKs comunitários Dart com o pipeline de compilação WASM do Flutter Web moderno e dependência de quotas de relay em nuvem.

---

## 3. Escopo e Entregas

1. **Abstração de Provedor Injetado (`InjectedWalletProvider`):**
   - Implementado em `lib/features/wallet/injected_wallet_provider.dart`.
   - Suporta detecção de disponibilidade (`isAvailable`), conexão (`connect` via `eth_requestAccounts`), leitura de rede (`getChainId`) e assinatura de mensagens (`signMessage` via `personal_sign`).
   - Fornece `NoopInjectedWalletAdapter` para segurança em ambientes não-web e `MockInjectedWalletAdapter` para automação de testes com simulação de aprovação e rejeição (Erro 4001).

2. **PoC de Assinatura Criptográfica de Desafio (EIP-191):**
   - Método `signMessage` integrado ao `WalletNotifier` (`lib/data/repositories/wallet_repository.dart`).
   - Permite que o usuário assine um desafio textual de autenticação (`DAI Chain Authentication Challenge`) demonstrando posse da chave pública sem gastar gás e sem transitar com chaves privadas.
   - Exibição da assinatura resultante no container `wallet_signature_result_text` com botão de cópia rápida.

3. **Feature Flagging (`WalletFeatureFlags`):**
   - Implementado em `lib/core/config/wallet_feature_flags.dart`.
   - Controla a disponibilização da opção na interface através de `enableInjectedProvider`.
   - Se `false`: oculta o card e botão `wallet_connect_injected_button` sem quebrar as outras opções de criação ou conexão manual.
   - Se `true`: habilita o fluxo de 1 clique via MetaMask.

4. **Interface de Usuário (`WalletPage`):**
   - Atualizada em `lib/features/wallet/wallet_page.dart`.
   - Inclui botão de conexão injetada com chave `wallet_connect_injected_button`.
   - Exibe badge destacado `EXTENSÃO WEB3 (METAMASK)` e card dedicado para a PoC de assinatura quando conectada via extensão.

5. **Documentação Técnica e ADR:**
   - Criado `docs/ADR_WALLET_CONNECT_WEB.md` contendo a matriz comparativa detalhada, avaliação de WASM e fundamentação da decisão.

---

## 4. Arquivos Criados e Modificados

- `lib/core/config/wallet_feature_flags.dart`: Definição de feature flags e provedor Riverpod.
- `lib/features/wallet/injected_wallet_provider.dart`: Interface abstrata, NoopAdapter e MockAdapter.
- `lib/domain/wallet/wallet_state.dart`: Inclusão de `WalletMode.injected`, `lastSignature`, `chainId` e `isSigning`.
- `lib/data/repositories/wallet_repository.dart`: Integração de `connectInjectedWallet` e `signMessage`.
- `lib/features/wallet/wallet_page.dart`: Atualização da UI com Injected Provider, PoC de assinatura e controle por feature flags.
- `test/features/wallet/injected_wallet_adapter_test.dart`: Testes unitários do adapter e tratamento de erros.
- `test/features/wallet/wallet_feature_flags_test.dart`: Testes de ocultação da UI com flag off e visibilidade com flag on.
- `test/features/wallet/wallet_sign_poc_test.dart`: Teste de integração do fluxo de conexão e assinatura EIP-191.
- `docs/ADR_WALLET_CONNECT_WEB.md`: Architecture Decision Record sobre provedores externos.

---

## 5. Evidências de Teste e Qualidade

- **Análise Estática (`flutter analyze`):** 0 avisos, 0 erros (código 100% limpo).
- **Suíte de Testes Automatizados (`flutter test`):** 95 testes executados e aprovados (100% PASS).
- **Critério de Aceitação:** ADR escrito e aprovado; app funciona perfeitamente e não quebra com a flag off; PoC de assinatura validada.
- **Compilação Web:** Validada com sucesso.

# Sprint 11 — Wallet connect / create (Web)

## 1. Objetivo Executivo
Implementar o módulo de carteira Web (W01) permitindo a criação de carteiras custodiais via Orquestrador (`POST /Wallet/create`) com eliminação rigorosa e recursiva de chaves privadas (`stripPrivateKeys`), além de disponibilizar a conexão manual de endereços EVM existentes em modo *watch-only*. O design garante exibição de endereço público truncado (`0x71C6...3B29`), botão de cópia com feedback visual e **zero armazenamento ou exibição de chaves privadas no navegador**.

---

## 2. Decisão de Produto Obrigatória: Modelo de Custódia na Web
> **Diretriz Canônica:** *Zero Chaves Privadas no Navegador Web.*

Em plataformas móveis (`wallet/`), chaves e seeds podem ser isoladas no chip do aparelho via KeyStore/Secure Enclave. Na Web, o uso de `localStorage` ou `sessionStorage` para segredos criptográficos impõe riscos críticos de exfiltração por Cross-Site Scripting (XSS) e extensões maliciosas de navegador.

A decisão de arquitetura estabelecida e documentada em [`docs/WEB_WALLET_CUSTODY_MODEL.md`](../WEB_WALLET_CUSTODY_MODEL.md) define dois modos seguros:
1. **Carteira Custodial Gerenciada (Server-Side Node):** O Orquestrador gera o par de chaves, e o frontend imediatamente descarta qualquer chave privada antes de gravar o estado em memória, mantendo apenas `address` e `publicKey`.
2. **Conectar Endereço Existente (Watch-Only):** O usuário informa seu endereço EVM público (`0x...` com 40 hex chars) para acompanhamento de saldos e transações sem nunca fornecer seed ou chave privada.

---

## 3. Escopo e Entregas

1. **Domínio e Estado Imutável (`WalletState`):**
   - Implementado em `lib/domain/wallet/wallet_state.dart`.
   - Modos de operação: `WalletMode.none`, `WalletMode.custodial` e `WalletMode.connected`.
   - Propriedades utilitárias: `hasWallet`, `truncatedAddress` (`0x1234...5678`), `isLoading`, `errorMessage` e `successMessage`.

2. **Repositório e Notifier (`WalletRepository` & `WalletNotifier`):**
   - Implementados em `lib/data/repositories/wallet_repository.dart`.
   - Integração com `OrquestradorApi.createWallet()` aplicando `stripPrivateKeys` e expurgo de chaves residuais.
   - Validador `isValidAddress(String address)` para formatos EVM (`^0x[a-fA-F0-9]{40}$`).
   - Sincronização automática com a sessão do usuário (`AuthState.user?['WalletAddress']`).

3. **Interface de Usuário (`WalletPage`):**
   - Implementada em `lib/features/wallet/wallet_page.dart` (substituindo o antigo stub).
   - **Painel Inicial (sem carteira):** Opções claras em GlassPanels para "Criar Carteira via Orquestrador" e "Conectar Endereço Existente".
   - **Card de Carteira Ativa:**
     - Endereço truncado em destaque com chave `wallet_truncated_address_text`.
     - Endereço completo selecionável com chave `wallet_full_address_text`.
     - Botão de cópia rápida `wallet_copy_address_button` com feedback no Clipboard e SnackBar.
     - Badges de identificação: Rede (`0xAE7 • DAI CHAIN`) e Modo (`CUSTÓDIA GERENCIADA` ou `WATCH-ONLY`).
     - Botão de desconexão com chave `wallet_disconnect_button`.
     - Card de transparência técnica sobre o modelo de segurança adotado.

4. **Roteamento Integrado:**
   - Atualizado `lib/app/router.dart` para renderizar `const WalletPage()` na rota `/wallet`.

5. **Documentação de Arquitetura:**
   - Criado `docs/WEB_WALLET_CUSTODY_MODEL.md` com análise de riscos, diagrama de arquitetura e roadmap para a Sprint 12 (MetaMask/WalletConnect).

---

## 4. Arquivos Criados e Modificados

- `lib/domain/wallet/wallet_state.dart`: Estado imutável e modos de custódia da carteira Web.
- `lib/data/repositories/wallet_repository.dart`: Repositório, sanitização profunda e notifier da carteira.
- `lib/features/wallet/wallet_page.dart`: Interface responsiva completa de gestão de carteira.
- `lib/app/router.dart`: Associação da nova `WalletPage` à rota protegida `/wallet`.
- `test/data/repositories/wallet_repository_test.dart`: Testes de sanitização, validação de endereço e ciclo de vida do notifier.
- `test/features/wallet/wallet_page_test.dart`: Testes de widget da criação custodial, conexão de endereço, cópia e ausência de chaves privadas.
- `docs/WEB_WALLET_CUSTODY_MODEL.md`: Documento de decisão de arquitetura e modelo de custódia na Web.

---

## 5. Evidências de Teste e Qualidade

- **Análise Estática (`flutter analyze`):** 0 avisos, 0 erros (código 100% limpo).
- **Suíte de Testes Automatizados (`flutter test`):** 89 testes executados e aprovados (100% PASS).
- **Critério de Aceitação W01:** Criação via Orquestrador OK; sanitização `stripPrivateKeys` ativa; UI não expõe e não solicita nenhuma chave privada.
- **Compilação Web:** Validada com sucesso.

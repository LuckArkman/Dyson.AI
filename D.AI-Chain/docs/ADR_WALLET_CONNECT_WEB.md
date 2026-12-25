# ADR: Avaliação Técnica de Provedores Externos na Web (MetaMask vs WalletConnect)

**Status:** Decisão Arquitetural Homologada (ADR)  
**Data:** 26/10/2026  
**Escopo:** `daichain_web` — Sprint 12 (Spike de Provedor Externo)  
**Contexto do Sistema:** Integração Web3 com a rede DAI Chain (`chainId: 0xAE7`, RPC: `:5097`)  

---

## 1. Contexto & Problema

Com a conclusão da Sprint 11, o aplicativo Web oferece suporte a:
1. Criação de carteiras custodiais no nó via `POST /Wallet/create` (com sanitização recursiva `stripPrivateKeys`).
2. Conexão manual de endereços EVM existentes em modo *watch-only*.

Para permitir que usuários assinem mensagens e transações utilizando suas próprias chaves privadas sem que o frontend tenha acesso aos segredos, foi conduzido o **Spike Técnico da Sprint 12** para avaliar a viabilidade de duas abordagens de integração na Web:
1. **Injected Provider (EIP-1193):** Conexão direta com extensões instaladas no navegador (`window.ethereum` — MetaMask, Rabby, Brave Wallet).
2. **WalletConnect v2 / Cloud Relay Modal:** Conexão com carteiras móveis através de pareamento por QR Code via bridge WebSockets.

---

## 2. Análise Técnica e Comparativa

| Critério | Injected Provider (`window.ethereum`) | WalletConnect v2 (Web Modal / AppKit) |
|---|---|---|
| **Padrão da Indústria** | EIP-1193 / EIP-1102 / EIP-191 | WalletConnect v2 Multi-chain Protocol |
| **Complexidade no Flutter Web** | **Baixa.** Interoperabilidade direta via `dart:js_interop` / JS bridge nativa do SDK. | **Muito Alta.** Requer empacotamento de polyfills Node.js (`crypto`, `buffer`, `stream`) para o browser. |
| **Compatibilidade com WASM** | **100% Compatível.** Não depende de `dart:html` legado nem eval dynamic. | **Problemático.** Pacotes comunitários não oficiais quebram no Flutter 3+ WASM. |
| **Dependência de Terceiros** | **Zero.** Comunicação direta cliente-extensão sem servidores intermediários. | **Alta.** Requer cadastro de `projectId` no portal Reown/WalletConnect Cloud e rate limits de Relay. |
| **Custódia das Chaves** | Chaves isoladas na extensão do usuário. Assinatura via popup nativo seguro. | Chaves isoladas no smartphone do usuário. |
| **Assinatura de Mensagens (PoC)** | Suporte nativo a `personal_sign` e `eth_signTypedData_v4`. | Suporte via relay WebSocket assíncrono. |
| **Suporte à rede DAI Chain (0xAE7)** | Suportado via `wallet_switchEthereumChain` e `wallet_addEthereumChain`. | Requer configuração de namespace EIP155 e relay customizado. |

---

## 3. Decisão Arquitetural (Go / No-Go)

### 3.1. Injected Provider (MetaMask / Rabby / Brave): **GO (Aprovado)**
* **Decisão:** Homologado para produção através da interface `InjectedWalletProvider`.
* **Benefícios:**
  - Desempenho instantâneo e zero dependências de servidores de terceiros.
  - Segurança estrita: o frontend recebe apenas o endereço público e o hash assinado; as chaves privadas jamais tocam o DOM ou a memória da aplicação Flutter Web.
  - PoC de assinatura EIP-191 validada com sucesso (`personal_sign`).

### 3.2. WalletConnect v2 Cloud Relay: **NO-GO (Adiado)**
* **Decisão:** Adiado para fase futura de maturidade do ecossistema Flutter Web WASM.
* **Justificativa Técnica:**
  - Os SDKs Dart existentes para WalletConnect v2 apresentam severos conflitos de dependência com as versões modernas do Flutter Web e não possuem suporte estável ao target de compilação WASM (`flutter build web --wasm`).
  - O overhead de gerenciar quotas de API em relay proprietário de terceiros adiciona um ponto único de falha desnecessário nesta fase inicial da rede DAI Chain.

---

## 4. Estratégia de Feature Flagging

Para garantir resiliência e permitir controle granular em tempo de execução:
* A flag `enableInjectedProvider` na classe `WalletFeatureFlags` controla a exibição da opção na interface:
  - **`true` (Padrão):** Exibe a opção de conexão com extensões Web3 e o botão de assinatura de desafio (PoC).
  - **`false`:** Oculta completamente a opção da interface sem quebrar o fluxo custodial ou watch-only.
* A flag `enableWalletConnect` permanece desativada (`false`) por padrão como reflexo do No-Go deste Spike.

---

## 5. Conclusão e Próximos Passos

O Spike foi concluído com sucesso dentro do time-box de 1 sprint.
A infraestrutura de carteira agora suporta tanto carteiras gerenciadas no nó quanto extensões descentralizadas no navegador, destravando o avanço para a **Sprint 13 (Consulta de Saldos e Portfólio on-chain)**.

# Modelo de Custódia e Gestão de Chaves na Web (`daichain_web`)

**Data de Publicação:** 26/10/2026  
**Status:** Decisão de Arquitetura & Produto Canônica (ADR)  
**Escopo:** Módulo de Carteira Web (W01 • Sprint 11) & Transações on-chain (Fase C)  
**Referência do Sistema:** `D.AI-Chain/docs/PLANO_FRONTEND_FLUTTER_WEB_40_SPRINTS.md`

---

## 1. Contexto e Motivação

No ecossistema DAI Chain / Aethom, o nó central do Orquestrador expõe um endpoint REST:
```http
POST /api/Wallet/create
```
Originalmente, a chamada retorna um par de chaves criptográficas (`PublicKey` e `PrivateKey`) geradas no nó para que um cliente faça custódia local.

No aplicativo mobile (`wallet/`), existe uma camada nativa de hardware secure storage (`FlutterSecureStorage` com Android KeyStore / iOS Secure Enclave) que permite isolamento criptográfico no chip do dispositivo.

No **ambiente de navegadores Web (Chrome, Edge, Firefox, Safari)**, **não existe** armazenamento seguro equivalente à prova de vazamentos. O uso de `localStorage`, `sessionStorage` ou `IndexedDB` para armazenar chaves privadas ou seed phrases na Web introduz vetores de ataque inaceitáveis:
1. **Cross-Site Scripting (XSS):** Qualquer vulnerabilidade ou injeção de script de terceiros pode ler `localStorage` e exfiltrar a chave privada do usuário.
2. **Extensões de Navegador Maliciosas:** Extensões instaladas no navegador com permissões de acesso ao DOM podem inspecionar memória e storage do cliente.
3. **Persistência Acidental / Caches:** Dispositivos compartilhados gravam dados de storage em disco sem criptografia de hardware atrelada ao TPM/Enclave.

---

## 2. Decisão de Produto e Arquitetura

Para garantir a **máxima segurança dos ativos e aderência estrita a compliance e UX**, a equipe de engenharia e produto adotou a seguinte estratégia canônica para a plataforma Web:

### Diretriz Principal:
> **Zero Chaves Privadas no Navegador Web.**
> O frontend `daichain_web` **NUNCA** armazena, exibe, manipula ou transita com chaves privadas ou seed phrases de carteiras.

---

## 3. Os Dois Modos de Operação Suportados

Para acomodar tanto usuários convencionais (Web2/Fintech) quanto usuários avançados de Web3, a `WalletPage` oferece dois fluxos de integração transparentes:

```
                                  ┌───────────────────────────┐
                                  │   WalletPage (daichain)   │
                                  └─────────────┬─────────────┘
                                                │
                       ┌────────────────────────┴────────────────────────┐
                       ▼                                                 ▼
        ┌─────────────────────────────┐                   ┌─────────────────────────────┐
        │  1. Carteira Custodial      │                   │  2. Conectar Endereço       │
        │     Gerenciada (Orquestrador)│                  │     Externo (Watch-Only)    │
        └──────────────┬──────────────┘                   └──────────────┬──────────────┘
                       │                                                 │
                       │ POST /Wallet/create                             │ Input manual do
                       ▼                                                 │ endereço EVM (0x...)
        ┌─────────────────────────────┐                                  ▼
        │  stripPrivateKeys Pipeline  │                   ┌─────────────────────────────┐
        │  (descarta chave privada)   │                   │  Validação Regex EVM        │
        └──────────────┬──────────────┘                   └──────────────┬──────────────┘
                       │                                                 │
                       └────────────────────────┬────────────────────────┘
                                                ▼
                                  ┌───────────────────────────┐
                                  │  WalletState (Memória)    │
                                  │  - truncatedAddress       │
                                  │  - network: 0xAE7         │
                                  │  - zero privateKeys       │
                                  └───────────────────────────┘
```

### 3.1. Modo 1: Carteira Custodial Gerenciada (Server-Side Node)
* **Público-alvo:** Usuários da plataforma que utilizam a conta cadastrada no Orquestrador.
* **Mecanismo:**
  1. O usuário clica em *"Criar Carteira Gerenciada"*.
  2. O cliente dispara `POST /Wallet/create`.
  3. O interceptor `stripPrivateKeys` (`OrquestradorApi`) e o `WalletRepository` realizam a **remoção imediata e recursiva** de qualquer campo contendo chaves privadas (`privateKey`, `PrivateKey`, `private_key`, `secret`, `seed`).
  4. Apenas o endereço público (`address`) e chave pública (`publicKey`) são gravados no `WalletState` em memória.
  5. A custódia e assinatura de operações ocorrem através do Orquestrador sob a sessão autenticada do usuário.

### 3.2. Modo 2: Conectar Endereço Existente (Watch-Only / Address Binding)
* **Público-alvo:** Usuários que já possuem uma carteira externa (MetaMask, Rabby, Ledger, Trezor).
* **Mecanismo:**
  1. O usuário informa seu endereço público (`0x...` com 40 caracteres hexadecimais).
  2. O `WalletRepository.isValidAddress` valida a estrutura do endereço EVM.
  3. O endereço é vinculado ao `WalletState` no modo `WalletMode.connected`.
  4. O usuário acompanha saldos, posições e histórico sem nunca expor suas chaves ao navegador.

---

## 4. Camadas de Defesa em Profundidade

Para assegurar que nenhum vazamento acidental ocorra:
1. **Sanitização HTTP (`OrquestradorApi`):**
   - Função pura recursiva `stripPrivateKeys` intercepta todas as respostas deserializadas de JSON.
2. **Defesa no Repositório (`WalletRepository`):**
   - Limpeza explícita com `remove('privateKey')` e bloqueio de propagação de chaves sensíveis.
3. **Imutabilidade do Estado (`WalletState`):**
   - O modelo de domínio contém estritamente `address`, `publicKey`, `mode`, `isLoading`, `errorMessage` e `successMessage`. Não existe atributo para chave privada.
4. **Inspeção de Interface (UI Testing):**
   - Teste automatizado de widget garante que a palavra `privateKey` ou inputs de segredos não existem na tela.
5. **Apresentação Visual Segura:**
   - O endereço é truncado por padrão (`0x71C6...3B29`), acompanhado de botão de cópia rápida para a área de transferência (`Clipboard.setData`).

---

## 5. Roadmap e Evolução (Sprint 12+)

* **Sprint 12 (Provedor Externo Injected / WalletConnect):** Spike técnico para conectar extensões injetadas (`window.ethereum`) e WalletConnect para assinatura descentralizada client-side sem manipulação de chaves pelo app.
* **Sprint 13 (Saldos e Portfólio):** Consulta de saldos por ativo para o endereço ativo na rede DAI Chain (`0xAE7`).
* **Sprint 14 (Enviar / Receber / QR):** Fluxo de transferência com locking contra duplo envio e geração de QR code para recebimento.

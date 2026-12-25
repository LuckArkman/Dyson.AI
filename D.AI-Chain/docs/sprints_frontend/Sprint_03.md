# Sprint 03 — Configuração, Logging Seguro e Matriz de Chain IDs

**Status:** concluída  
**Data:** 2026-10-26  

---

## 1. Objetivo

Centralizar as configurações de ambiente com suporte nativo a `--dart-define`, implementar logger com sanitização automática contra vazamento de segredos (chaves privadas, sementes e tokens Bearer), auditar e documentar as divergências de Chain ID no ecossistema .NET, e criar o serviço `ChainIdGuard` com banner visual reativo no `AppShell` para alertar conexões a redes incorretas.

---

## 2. Escopo executado

- **Configuração Centralizada (`AppConfig`):**
  - Variáveis configuráveis via compilação: `ORCHESTRATOR_URL`, `DAICHAIN_RPC_URL`, `CHAIN_ID`, `APP_NAME`, `PRODUCT_LINE` e `LOG_LEVEL`.
  - Propriedades canônicas: `canonicalChainId` (`0xAE7`) e `canonicalChainIdDecimal` (`2791`).
  - Métodos utilitários de conversão e parsing flexível (hexadecimal com/sem prefixo `0x`, maiúsculas/minúsculas e decimal).
  - Injeção de configuração com `setForTesting` e `reset`.
- **Logger Seguro (`AppLogger`):**
  - Filtro estrito por Regex que substitui dados sensíveis por marcadores antes de qualquer saída de console:
    - Chaves privadas hexadecimais de 64 caracteres $\rightarrow$ `[REDACTED_KEY_HEX]`.
    - Campos sensíveis em JSON (`privateKey`, `secret`, `seed`, `mnemonic`, `password`) $\rightarrow$ `[REDACTED]`.
    - Tokens JWT Bearer em cabeçalhos $\rightarrow$ `Bearer [REDACTED_JWT]`.
  - Suporte a múltiplos níveis de severidade (`debug`, `info`, `warning`, `error`).
- **Serviço de Guarda e Auditoria de Rede (`ChainIdGuard`):**
  - Consulta assíncrona ao método `eth_chainId` via JSON-RPC.
  - Avaliação pura e síncrona de Chain IDs reportados.
  - Tolerância a falhas: se o nó RPC estiver offline ou inacessível, o serviço reporta `ChainNetworkStatus.offline` sem travar a interface.
  - Detecção precisa de mismatch (`ChainNetworkStatus.mismatch`) para qualquer valor divergente de `0xAE7`.
  - StateNotifier e Providers Riverpod para integração reativa global.
- **Interface e Banner de Aviso (`NetworkMismatchBanner`):**
  - Componente de alerta visual proeminente com fundo vermelho/danger, ícone de atenção e texto explicativo.
  - Ações de reverificação (`onRetry`) e dispensa.
  - Integrado reativamente ao `AppShell`, exibindo o banner no topo das páginas quando há detecção de rede divergente.
- **Documentação de Governança de Rede:**
  - Criação do documento canônico [`D.AI-Chain/docs/CHAIN_IDS.md`](../CHAIN_IDS.md).

---

## 3. Análise técnica e auditoria de divergências no Backend (.NET)

A auditoria de código-fonte identificou 4 fontes divergentes de `chainId` nos controladores C#:

1. **`EthRpcController.cs` (EVM JSON-RPC `/`):** Retorna `"0xAE7"` (decimal: `2791`). **Canônico e correto**.
2. **`EthMethodRouter.cs` (StreamJsonRpc):** Retorna `"0x270f"` (decimal: `9999`). Divergente (POC Sprint 24 backend).
3. **`MainnetController.cs` (`api/mainnet/status`):** Retorna `chainId = 1111` (hex: `0x457`). Divergente.
4. **`TestnetController.cs` (`api/testnet/status`):** Retorna `chainId = 9999` (hex: `0x270F`). Divergente.

O `ChainIdGuard` protege o front-end contra essas inconsistências, garantindo que o usuário só interaja com nós configurados com `0xAE7`.

---

## 4. Arquivos criados / modificados

| Path | Ação | Descrição |
|:---|:---:|:---|
| `lib/core/config/app_config.dart` | Modificado | Suporte a `--dart-define`, parsing de chainId e helper decimal |
| `lib/core/logging/app_logger.dart` | Criado | Logger higienizado contra vazamento de chaves e credenciais |
| `lib/core/network/chain_id_guard.dart` | Criado | Serviço de validação de rede, notifiers e providers Riverpod |
| `lib/ui/components/network_mismatch_banner.dart` | Criado | Componente visual de alerta para rede incorreta |
| `lib/ui/shell/app_shell.dart` | Modificado | Inclusão reativa do banner de rede incorreta |
| `docs/CHAIN_IDS.md` | Criado | Matriz canônica de identificadores e relatório de auditoria |
| `test/core/config/app_config_test.dart` | Criado | Testes unitários de parsing e configuração |
| `test/core/logging/app_logger_test.dart` | Criado | Testes de sanitização de segredos no log |
| `test/core/network/chain_id_guard_test.dart` | Criado | Testes do guarda de rede (match, mismatch, RPC e offline) |
| `test/ui/components/network_mismatch_banner_test.dart` | Criado | Testes visuais do banner e integração no shell |

---

## 5. Testes executados

| Suíte de Testes | Quantidade | Resultado |
|:---|:---:|:---:|
| `flutter analyze` | 0 avisos / 0 lints | **PASS** |
| `app_config_test.dart` | 4 testes | **PASS** |
| `app_logger_test.dart` | 4 testes | **PASS** |
| `chain_id_guard_test.dart` | 5 testes | **PASS** |
| `network_mismatch_banner_test.dart` | 2 testes | **PASS** |
| `primary_button_test.dart` | 3 testes | **PASS** |
| `status_chip_test.dart` | 2 testes | **PASS** |
| `app_shell_test.dart` | 3 testes | **PASS** |
| `smoke_app_test.dart` | 1 teste | **PASS** |
| **Total da Suíte** | **25 testes automatizados** | **PASS (25/25)** |

---

## 6. Critérios de aceitação (AC)

| Requisito | Critério | Status |
|:---|:---|:---:|
| **AC-01** | `AppConfig` com suporte a `--dart-define` testável | **PASS** |
| **AC-02** | `AppLogger` sem vazamento de chaves ou Bearer tokens | **PASS** |
| **AC-03** | `ChainIdGuard` com tolerância offline e detecção de mismatch | **PASS** |
| **AC-04** | Banner visual de rede incorreta renderizado no Shell | **PASS** |
| **AC-05** | Documentação técnica emitida em `docs/CHAIN_IDS.md` | **PASS** |

---

## 7. Próxima Sprint

**Sprint 04 — Cliente HTTP centralizado e interceptor stripPrivateKeys**:
- Implementação de wrapper HTTP com injeção automática de Bearer JWT.
- Pipeline interceptor recursivo `stripPrivateKeys` garantindo sanitização profunda em responses de `/Wallet/create`.
- Tratamento de timeout, retry seguro e erro de rede padronizado.

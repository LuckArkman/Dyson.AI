# Matriz Canônica de Chain IDs e Auditoria de Inconsistências

**Data de Emissão:** 2026-10-26  
**Documento Técnico:** D.AI-Chain / Aethos / Flutter Web  

---

## 1. Identificador Canônico de Rede

O identificador oficial e canônico para a rede **Aethos / DAI Chain** na camada Web3 é:

- **Hexadecimal:** `0xAE7`
- **Decimal:** `2791`
- **Símbolo Nativo:** `AETH` / `DAI`
- **Nome da Rede:** `Aethos AI-Chain (DAI Chain)`
- **Porta RPC Padrão:** `:5097` (JSON-RPC na raiz `/`)
- **Porta Orquestrador:** `:5001` (`/api/*`)

Qualquer carteira EVM (MetaMask, Rabby, Coinbase Wallet, WalletConnect) deve ser configurada estritamente com `chainId: 0xAE7` (decimal: `2791`).

---

## 2. Auditoria de Inconsistências e Drift no Backend (.NET)

Durante a auditoria do monorepo realizada na Sprint 03, constatou-se uma divergência significativa de valores de `chainId` entre diferentes controllers e routers dentro do projeto `Aethos.Presentation.RPC`:

| Componente / Arquivo | Rota / Método | Chain ID Reportado | Equivalente Hex / Dec | Status de Alinhamento |
| :--- | :--- | :---: | :---: | :---: |
| **`EthRpcController.cs`** | `POST /` (`eth_chainId`) | `"0xAE7"` | `0xAE7` (2791) | **CANÔNICO / CORRETO** |
| **`EthMethodRouter.cs`** | `[JsonRpcMethod("eth_chainId")]` | `"0x270f"` | `0x270F` (9999) | ⚠️ **DIVERGENTE** (Mock POC antigo) |
| **`MainnetController.cs`**| `GET /api/mainnet/status` | `1111` | `0x457` (1111) | ⚠️ **DIVERGENTE** (Rest API antiga) |
| **`TestnetController.cs`**| `GET /api/testnet/status` | `9999` | `0x270F` (9999) | ⚠️ **DIVERGENTE** (Rest API antiga) |
| **`wallet/app_config.dart`** | `AppConfig.chainId` | `'0xAE7'` | `0xAE7` (2791) | **ALINHADO** |
| **`daichain_web` (Web)** | `AppConfig.canonicalChainId` | `'0xAE7'` | `0xAE7` (2791) | **ALINHADO** |

---

## 3. Detalhamento dos Componentes Analisados

### A. `EthRpcController.cs` (Alinhado)
```csharp
[HttpPost]
public async Task<IActionResult> HandleJsonRpc([FromBody] JsonRpcRequest request)
{
    switch (request.Method.ToLowerInvariant())
    {
        case "eth_chainid":
            return Ok(new { jsonrpc = "2.0", id = request.Id, result = "0xAE7" });
...
```
- **Avaliação:** Este é o endpoint consumido por chamadas padrão EVM via POST HTTP na porta `:5097`. Está perfeitamente alinhado com o cliente Flutter (`0xAE7`).

### B. `EthMethodRouter.cs` (Divergente)
```csharp
[JsonRpcMethod("eth_chainId")]
public string ChainId()
{
    // Hash hex do ChainID Aethos (Exemplo: 9999 -> 0x270f)
    return "0x270f"; 
}
```
- **Avaliação:** Criado durante a Sprint 24 do backend como protótipo com `StreamJsonRpc`. Retorna `0x270f` (9999), gerando incompatibilidade se utilizado por clientes Web3.

### C. `MainnetController.cs` & `TestnetController.cs` (Divergentes)
- `MainnetController.cs` retorna `chainId = 1111`.
- `TestnetController.cs` retorna `chainId = 9999`.
- **Avaliação:** Endpoints REST informativos criados para fins de dashboard, mas que não utilizam a notação hexadecimal e divergem do valor oficial EVM.

---

## 4. Estratégia de Mitigação Implementada no Front-end

Para proteger a integridade das transações e evitar envio de fundos para redes incompatíveis, o Flutter Web implementa:

1. **`ChainIdGuard` (`lib/core/network/chain_id_guard.dart`):**
   - Normaliza qualquer resposta (hex com ou sem `0x`, maiúsculas ou minúsculas, ou inteiros decimais).
   - Compara o valor detectado com a constante canônica `AppConfig.canonicalChainIdDecimal` (`2791`).
   - Tolera indisponibilidade ou offline do nó RPC sem causar travamento ou tela vermelha no aplicativo.
2. **`NetworkMismatchBanner` (`lib/ui/components/network_mismatch_banner.dart`):**
   - Se o RPC ou o provedor externo reportar qualquer ID diferente de `0xAE7` (como `0x270F` ou `1111`), um banner persistente de aviso em vermelho é fixado no topo da interface alertando o usuário:
   > *"Rede incorreta: detectado 0x270F (9999) — esperado 0xAE7 (2791) (Aethos / DAI Chain)"*
   - O banner inclui botão para reverificação direta após troca de rede.

---

## 5. Recomendações de Ação no Backend C#

Para eliminar definitivamente o débito técnico:
1. Atualizar `EthMethodRouter.cs` para retornar `"0xAE7"` no método `ChainId()`.
2. Padronizar `MainnetController.cs` para retornar `chainId = 2791` (ou `"0xAE7"`).
3. Padronizar `TestnetController.cs` para utilizar um ID segregado explícito (ex.: `0xAE8` / `2792`) devidamente refletido na documentação e no `--dart-define` do frontend.

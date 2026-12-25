# Diretrizes de Segurança Front-End & Hardening Web (Sprint 34)

## 1. Visão Geral e Modelo de Ameaças

O front-end Web da plataforma **DAI Chain (Aethom)** opera em ambiente de navegador com interação direta com nós da rede blockchain (EVM Chain ID `0xAE7 / 2791`), serviços do Orquestrador (`:5001`) e controladores da chain (`:5097`).

Devido à natureza financeira e descentralizada das operações, a aplicação segue as diretrizes da OWASP Front-End Top 10 e mitigações criptográficas rigorosas.

---

## 2. Content-Security-Policy (CSP) & Headers de Hardening

A Content-Security-Policy (CSP) foi implementada no servidor web Nginx (`nginx.conf`) e como meta-tag de paridade no `web/index.html`:

```nginx
add_header Content-Security-Policy "default-src 'self'; script-src 'self' 'unsafe-eval' 'wasm-unsafe-eval' blob:; style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; font-src 'self' data: https://fonts.gstatic.com; img-src 'self' data: blob: https:; connect-src 'self' http://localhost:5001 http://localhost:5097 http://127.0.0.1:5001 http://127.0.0.1:5097 https://api.dicebear.com ws: wss:; frame-ancestors 'none'; object-src 'none'; base-uri 'self'; form-action 'self';" always;
```

### 2.1 Justificativa das Diretivas CSP:
* **`default-src 'self'`**: restringe o carregamento de recursos por padrão à mesma origem.
* **`script-src 'self' 'unsafe-eval' 'wasm-unsafe-eval' blob:`**: permite a execução dos scripts do Flutter Web Engine (Canvaskit / HTML Renderer) e módulos WebAssembly, isolando qualquer injeção de scripts externos de CDNs desconhecidas.
* **`style-src` & `font-src`**: autoriza as fontes oficiais Google Fonts (`Outfit` e `Space Grotesk`) e assets locais.
* **`connect-src`**: restringe conexões de API estritamente ao Orquestrador (`:5001`), nó da chain (`:5097`), avatares determinísticos DiceBear e canais WebSocket.
* **`frame-ancestors 'none'`**: bloqueia completamente a renderização da aplicação dentro de iframes (prevenção absoluta contra **Clickjacking**).
* **`object-src 'none'`**: bloqueia plugins legados inseguros (Flash, Java, Silverlight).

### 2.2 Cabeçalhos HTTP Complementares (OWASP):
* **`X-Frame-Options: DENY`**: proteção redundante contra framing.
* **`X-Content-Type-Options: nosniff`**: impede que o navegador adivinhe tipos MIME diferentes dos declarados (MIME sniffing).
* **`X-XSS-Protection: 1; mode=block`**: ativa o filtro XSS em navegadores legados.
* **`Referrer-Policy: strict-origin-when-cross-origin`**: protege vazamento de paths sensíveis de URLs em navegações externas.
* **`Permissions-Policy: camera=(), microphone=(), geolocation=(), payment=()`**: bloqueia acesso de APIs sensíveis de hardware do dispositivo.

---

## 3. Higiene XSS e Sanitização de Textos

No Flutter Web, a árvore de widgets nativa (`Text`, `RichText`, etc.) não interpreta HTML cru no DOM (trata os dados como strings literais de renderização gráfica no Canvas/Skia). Mesmo assim, para garantir conformidade em logs, exportações e eventuais componentes ricos, foi criado o `SecuritySanitizer` (`lib/core/security/security_sanitizer.dart`):

1. **Remoção de Tags HTML e Scripts (`SecuritySanitizer.stripHtml`)**:
   - Elimina tags `<script>`, `<iframe>`, `<object>`, `<embed>`, `<style>`, etc.
2. **Higienização Geral (`SecuritySanitizer.sanitizeText`)**:
   - Remove caracteres de controle ASCII invisíveis (`\x00-\x1F`).
3. **Validação de URIs (`SecuritySanitizer.sanitizeUri`)**:
   - Bloqueia esquemas perigosos de injeção (`javascript:`, `vbscript:`, `data:text/html`).
   - Apenas esquemas legítimos (`http:`, `https:`, `ipfs:`, `daichain:`) e caminhos relativos são permitidos.
4. **Detecção de Payloads Maliciosos (`SecuritySanitizer.hasMaliciousPayload`)**:
   - Detecta assinaturas de ataque em notas de pagamento, descrições de contatos e metadados de NFTs.
5. **Validação de Endereços EVM (`SecuritySanitizer.sanitizeAddress`)**:
   - Garante conformidade estrita com o padrão hexadecimal `0x[a-fA-F0-9]{40}`.

---

## 4. Gestão de Chaves e Armazenamento Seguro (Review de Storage)

Em conformidade com a seção §1.4 do plano mestre de segurança:

1. **Zero Chaves Privadas no Front-End:**
   - A plataforma adota modelo custodial gerenciado pelo nó/Orquestrador e provedor injetado Web3 (MetaMask/Rabby).
   - O front-end **nunca armazena chaves privadas, mnemonics ou seeds**.
2. **Armazenamento Volátil de Sessão (`SessionTokenStore`):**
   - O JWT do usuário é mantido estritamente em **memória volátil** durante a aba ativa (`_memoryToken`).
   - O uso de `localStorage` para tokens de autenticação é estritamente proibido, mitigando vazamentos por roubo de storage em caso de XSS.
3. **Filtro Recursivo Compulsório de Respostas de API (`stripPrivateKeys`):**
   - Toda resposta JSON vinda de clientes HTTP passa por remoção compulsória e recursiva de qualquer campo contendo `privateKey`, `private_key`, `secret`, `seed` ou `mnemonic`.

---

## 5. Auditoria do Release Bundle (Zero PK no JS Bundle)

Para satisfazer o **Critério de Aceite (AC) da Sprint 34**, foi implementado o script automatizado de auditoria:
`tool/audit_bundle_security.sh`

### Execução do Script:
```bash
bash tool/audit_bundle_security.sh
```

### Resultado da Auditoria:
```
==========================================================
 [SECURITY AUDIT] Auditoria de Hardening do Bundle Web
 Diretório: build/web
==========================================================
[*] Verificando ausência de chaves privadas em arquivos JavaScript, WASM e JSON...
[+] Zero chaves privadas ou certificados confidenciais detectados nos arquivos JS/JSON.
[+] Content-Security-Policy verificado em nginx.conf e web/index.html.
[+] SessionTokenStore mantido estritamente em memória volátil.
==========================================================
 [AUDIT APROVADO] Conformidade total com o Critério de Aceite da Sprint 34.
==========================================================
```

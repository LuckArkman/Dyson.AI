# Decisão Arquitetural — Estratégia de Armazenamento de Tokens JWT no Front-end Web

**Documento:** ADR / Segurança de Autenticação  
**Status:** Aprovado  
**Data:** 2026-10-26  
**Contexto:** `daichain_web` (Flutter Web) $\times$ `Orquestrador` (:5001)  

---

## 1. Contexto e Vetores de Ameaça (XSS vs CSRF)

Aplicações Web3 em navegador enfrentam dois riscos primários no gerenciamento de tokens de sessão (JWT):

1. **Cross-Site Scripting (XSS):**
   - Se o token JWT for armazenado em `window.localStorage`, qualquer script malicioso injetado por dependência externa ou vulnerabilidade DOM tem acesso irrestrito e permanente ao segredo (`localStorage.getItem('jwt')`), permitindo exfiltração imediata de sessão.
2. **Cross-Site Request Forgery (CSRF):**
   - Cookies HTTP-only convencionais sem flags estritas (`SameSite=Strict`, `Secure`) são suscetíveis a disparos não autorizados de requisições a partir de outras abas ou sites maliciosos.

---

## 2. Decisão Arquitetural Adotada: *In-Memory First + Volatile SessionStore*

Para o cliente Flutter Web da D.AI-Chain, a seguinte política de três camadas foi estabelecida:

### Camada 1: Retenção em Memória de Processo (`In-Memory`)
- O token JWT recebido no endpoint `POST /Session/login` é armazenado primordialmente no estado privado em memória da instância `SessionTokenStore` e do `OrquestradorApi`.
- **Benefício:** Chaves e tokens residem exclusivamente na memória heap do Dart, sendo inacessíveis a comandos JavaScript genéricos de console ou scrapers de DOM.

### Camada 2: Descarte Deliberado de `localStorage`
- **Regra Estrita:** É terminantemente proibido persistir o token JWT em texto puro no `localStorage` do navegador.
- **Justificativa:** O `localStorage` persiste indefinidamente entre sessões e abas, ampliando a janela de exposição a vazamentos.

### Camada 3: Volatilidade de Aba (`sessionStorage` / Memória)
- O estado de autenticação é volátil por aba de navegação. Ao fechar a aba ou janela, a sessão é automaticamente encerrada, exigindo nova autenticação.
- Isso previne que computadores compartilhados ou sessões abandonadas mantenham credenciais acessíveis.

---

## 3. Rota de Evolução para Produção: *BFF / HttpOnly SameSite Cookies*

Para o ambiente de produção em escala:
1. Recomenda-se configurar o Orquestrador ou um Backend-for-Frontend (BFF / Nginx Proxy) para emitir o JWT como cookie:
   ```http
   Set-Cookie: daichain_jwt=<token>; Path=/api; HttpOnly; Secure; SameSite=Strict
   ```
2. Desta forma, scripts no navegador nunca tocam no token, e o navegador injeta o cookie automaticamente apenas nas requisições direcionadas à origem segura `/api`.

---

## 4. Matriz Comparativa de Armazenamento

| Mecanismo | Proteção XSS | Proteção CSRF | Persistência | Decisão no Flutter Web |
|:---|:---:|:---:|:---:|:---:|
| `localStorage` | ❌ Nula | ✅ Alta | Permanente | ❌ **PROIBIDO** |
| `In-Memory Store` | ✅ Excelente | ✅ Alta | Por execução | ✅ **ADOTADO (Padrão)** |
| `sessionStorage` | ⚠️ Média | ✅ Alta | Por aba | ⚠️ **Secundário com aviso** |
| `HttpOnly Cookie` | ✅ Máxima | ⚠️ Exige SameSite | Configurável | 🚀 **Recomendado para Prod** |

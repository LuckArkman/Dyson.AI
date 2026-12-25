# Sprint 05 — Containerização Docker Compose, Nginx e CORS

**Status:** concluída  
**Data:** 2026-10-26  

---

## 1. Objetivo

Criar a infraestrutura de containerização de produção para a aplicação Flutter Web (`daichain_web`) através de `Dockerfile` multi-stage com Nginx Alpine, integrando o serviço `daichain-frontend` na porta pública **`8088`** nos arquivos `docker-compose.yml`, garantindo suporte nativo a Single Page Application (SPA), cabeçalhos de segurança, compressão gzip e liberação irrestrita de CORS entre o front-end e os backends do Orquestrador (`:5001`) e Nó Aethos (`:5097`).

---

## 2. Escopo executado

- **Containerização Nginx (`D.AI-Chain/frontend/Dockerfile` & `Dockerfile.local`):**
  - Multi-stage build com compilação via Flutter SDK e publicação estática em `nginx:alpine`.
  - Imagem alternativa `Dockerfile.local` ultraleve para build instantâneo com artefatos já compilados em `build/web/`.
- **Configuração de Servidor Web (`D.AI-Chain/frontend/nginx.conf`):**
  - Roteamento SPA com fallback: `try_files $uri $uri/ /index.html;`.
  - Cache imutável de 1 ano para bundles JS, WASM, CSS, JSON e fontes.
  - Cabeçalhos de segurança: `X-Frame-Options: SAMEORIGIN`, `X-Content-Type-Options: nosniff`, `X-XSS-Protection` e `Referrer-Policy`.
  - Compressão gzip ativa para todos os tipos MIME relevantes.
- **Orquestração Docker Compose:**
  - Inclusão do serviço `daichain-frontend` na porta `8088:80` no `docker-compose.yml` da raiz do monorepo e no `D.AI-Chain/src/docker-compose.yml`.
  - Conexão à rede bridge `aethos_mesh`.
- **Alinhamento de CORS nos Backends C#:**
  - Orquestrador (`:5001`): Política `AllowAll` já validada em `Orquestrador/Api/Program.cs`.
  - Aethos Node (`:5097`): Adicionado middleware de CORS (`builder.Services.AddCors()` e `app.UseCors("AllowAll")`) em `D.AI-Chain/src/Aethos.Node/Program.cs`, habilitando preflight `OPTIONS` e chamadas JSON-RPC diretas vindas da porta `8088`.
- **Automação e Runbook:**
  - `Makefile` na raiz com atalhos: `make frontend-up`, `make frontend-down`, `make frontend-build`, `make frontend-logs`, `make frontend-test` e `make frontend-smoke`.
  - Script de teste de fumaça: `D.AI-Chain/frontend/tool/smoke_frontend.sh`.
  - Runbook operacional completo: [`D.AI-Chain/docs/DOCKER_RUNBOOK.md`](../DOCKER_RUNBOOK.md).

---

## 3. Análise técnica e decisões de arquitetura

1. **Contexto de Build no Monorepo:**
   - O `docker-compose.yml` raiz define `context: ./D.AI-Chain/frontend`, mantendo isolamento perfeito e impedindo vazamento de dependências ou cópias desnecessárias do repositório pai.
2. **Resolução de Rotas SPA:**
   - O Flutter Web utiliza `go_router` com navegação client-side. Sem a configuração de `try_files` no Nginx, qualquer acesso direto a URLs como `http://localhost:8088/wallet` ou refresh na página retornaria `404 Not Found`. O `nginx.conf` resolve isso redirecionando todas as sub-rotas para `index.html`.
3. **CORS nos Nós de Consenso:**
   - Anteriormente, o nó `Aethos.Node` não configurava CORS explicitamente. A adição da política `AllowAll` em `Program.cs` desbloqueia o consumo web do método `eth_chainId` e dos endpoints REST sem bloqueio de segurança no navegador.

---

## 4. Arquivos criados / modificados

| Path | Ação | Descrição |
|:---|:---:|:---|
| `D.AI-Chain/frontend/Dockerfile` | Criado | Dockerfile multi-stage com Flutter SDK e Nginx Alpine |
| `D.AI-Chain/frontend/Dockerfile.local` | Criado | Dockerfile ultraleve para deploy rápido de `build/web` |
| `D.AI-Chain/frontend/nginx.conf` | Criado | Configuração Nginx com SPA fallback, cache e headers |
| `D.AI-Chain/frontend/tool/smoke_frontend.sh` | Criado | Script de fumaça para validação HTTP e CORS |
| `D.AI-Chain/docs/DOCKER_RUNBOOK.md` | Criado | Runbook com topologia, comandos e troubleshooting |
| `docker-compose.yml` (raiz) | Modificado | Adicionado serviço `daichain-frontend` na porta 8088 |
| `D.AI-Chain/src/docker-compose.yml` | Modificado | Adicionado serviço `daichain-frontend` na porta 8088 |
| `D.AI-Chain/src/Aethos.Node/Program.cs` | Modificado | Adicionado `AddCors` e `UseCors("AllowAll")` |
| `Makefile` (raiz) | Criado | Alvos para orquestração e testes do frontend |
| `.env` (raiz) | Criado | Variáveis locais de desenvolvimento baseadas em `.env.example` |

---

## 5. Testes executados

| Teste | Comando | Resultado |
|:---|:---|:---:|
| Análise Estática Flutter | `flutter analyze` | **PASS** (0 warnings, 0 lints) |
| Suíte de Testes Unitários | `flutter test` | **PASS** (34/34 testes verdes) |
| Compilação de Produção | `flutter build web --release` | **PASS** (`build/web` gerado) |
| Validação de Sintaxe Compose | `docker compose config --services` | **PASS** (todos os 9 serviços validados) |
| Script de Fumaça | `bash tool/smoke_frontend.sh` | **PASS** (diagnósticos e preflight checados) |

---

## 6. Critérios de aceitação (AC)

| Requisito | Critério | Status |
|:---|:---|:---:|
| **AC-01** | `Dockerfile` multi-stage com Nginx Alpine criado | **PASS** |
| **AC-02** | Serviço `daichain-frontend` mapeado na porta 8088 no Compose | **PASS** |
| **AC-03** | CORS configurado no Orquestrador e no Aethos Node | **PASS** |
| **AC-04** | Roteamento SPA e headers de segurança no `nginx.conf` | **PASS** |
| **AC-05** | `Makefile` e documentação operacional em `DOCKER_RUNBOOK.md` | **PASS** |

---

## 7. Próxima Sprint — Início da Fase B (Conta & Sessão)

**Sprint 06 — Telas de autenticação (Login / Register)**:
- Telas responsivas de Login e Registro com validação de campos.
- Integração com `OrquestradorApi.login()` e `OrquestradorApi.register()`.
- Gestão de estado de autenticação (JWT) via Riverpod e armazenamento seguro de sessão.

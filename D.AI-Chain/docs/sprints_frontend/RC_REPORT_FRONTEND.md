# Relatório de Release Candidate (RC1) — D.AI-Chain Frontend Web

**Data de Emissão:** 26 de Outubro de 2026  
**Versão:** Release Candidate 1 (`v0.1.0-rc1`)  
**Commit Baseline:** Sprint 39  
**Status Geral:** **APROVADO PARA HOMOLOGAÇÃO FINAL (Sprint 40)**

---

## 1. Resumo Executivo

Este documento consolida o **Relatório de Release Candidate (RC1)** do frontend web da plataforma **D.AI-Chain / Aethom** (`daichain_web`). Ele atesta que todos os fluxos críticos de ponta a ponta (E2E), critérios de segurança, acessibilidade, internacionalização, performance e cobertura automatizada de testes foram concluídos e validados conforme os objetivos das Sprints 01 a 39.

---

## 2. Matriz de Validação dos Fluxos Críticos E2E

A suíte ponta a ponta (`test/e2e/critical_flows_e2e_test.dart` e `integration_test/app_e2e_test.dart`) cobre o ciclo de vida completo do usuário no frontend:

| Fluxo Crítico | Rota | Etapas Validadas | Status |
|---|---|---|---|
| **1. Registro de Conta** | `/auth/register` | Preenchimento de dados cadastrais, validação de regras de senha forte, endereço EVM opcional, aceite obrigatório de termos legais (`register_terms_checkbox`) e envio para o Orquestrador. | **PASS** |
| **2. Autenticação & Redirecionamento** | `/auth/login` | Login com e-mail e senha, armazenamento do token JWT em memória volátil segura (`SessionTokenStore`), gatilho reativo via `RouterRefreshNotifier` e redirecionamento para rota de destino. | **PASS** |
| **3. Dashboard & Saldo Multiativo** | `/` e `/wallet` | Apresentação do `BalanceHero`, consulta de ativos DTC, ETH, USDT e BTC, formatação de moeda cultural via `AmountCents` e exibição de endereço EVM truncado. | **PASS** |
| **4. Compra Spot de DTC** | `/trade/buy` | Seleção de quantidade (50.0 DTC), cálculo de cotação em tempo real ($ 75.00 USD), avanço para preview, confirmação de ordem no Marketplace e renderização de feedback de sucesso. | **PASS** |
| **5. Higiene de Sessão e Logout** | `/profile` e Global | Ação de logout e ejeção imediata em caso de expiração 401, com limpeza de tokens de sessão em memória. | **PASS** |
| **6. Resiliência Backend Down** | Global | Se os serviços `:5001` (Orquestrador) ou `:5097` (Nó) estiverem temporariamente offline, o frontend ativa o fallback gracioso localmente sem qualquer travamento (*Zero Crashes*). | **PASS** |

---

## 3. Indicadores Globais de Qualidade e Governança

| Indicador | Meta / Limite | Resultado Medido na RC1 | Status |
|---|---|---|---|
| **Análise Estática (`flutter analyze`)** | 0 erros, avisos ou infos | **0 issues** (com `--fatal-infos --fatal-warnings`) | **100% LIMPO** |
| **Suíte de Testes Automatizados** | 100% testes aprovados | **380 testes passando** (0 falhas) | **APROVADO** |
| **Tamanho do Bundle (`main.dart.js`)** | $\le 4.50\text{ MB}$ uncompressed | **3.58 MB** (3.757.235 bytes) | **APROVADO** |
| **Tamanho Transferência Gzip** | $\le 1.25\text{ MB}$ | **1.01 MB** (1.066.941 bytes) | **APROVADO** |
| **Divisão de Chunks (Code Splitting)** | Módulos pesados diferidos | **6 chunks `.part.js`** gerados | **APROVADO** |
| **Poda de Fontes (Tree-Shaking)** | $\le 60\text{ KB}$ | **32.3 KB** (-98.1% Material, -99.4% Cupertino) | **APROVADO** |
| **Segurança e Sanitização** | Zero credenciais no bundle | **0 chaves detectadas** via `audit_bundle_security.sh` | **APROVADO** |
| **Content Security Policy (CSP)** | Headers estritos | CSP configurado em `nginx.conf` e `index.html` | **APROVADO** |
| **Acessibilidade (A11y)** | WCAG 2.1 AA | Usabilidade 100% teclado em Login/Send/Buy | **APROVADO** |
| **Internacionalização (i18n)** | Sem hardcode em P0 | Suporte bilíngue completo `pt-BR` e `en-US` | **APROVADO** |

---

## 4. Auditoria de Ambiente e Dependências de Infraestrutura

A execução do script `tool/run_e2e.sh` realizou o diagnóstico de conectividade com os serviços de backend:

- **Orquestrador (`http://localhost:5001`):** Modo determinístico / Lab Mock Fallback ativo (adequado para execução em ambientes isolados de CI/CD sem Docker daemon ativo).
- **Nó de Consenso (`http://localhost:5097`):** Modo determinístico / Lab Mock Fallback ativo.
- **Transparência de Laboratório:** Todos os módulos de trading, cotações e contratos expõem crachás visuais claros indicando o modo de simulação (*Honestidade D04 / C09*).

---

## 5. Checklist de Homologação para a Sprint 40

- [x] Suíte de testes E2E executando verde (`test/e2e/critical_flows_e2e_test.dart`).
- [x] Suíte de integração nativa do Flutter configurada (`integration_test/app_e2e_test.dart`).
- [x] Script de execução com diagnóstico de ambiente (`tool/run_e2e.sh`).
- [x] Pipeline de CI automatizado com 7 portões de qualidade (`tool/ci.sh` e `frontend-ci.yml`).
- [x] Orçamento de performance web estabelecido e verificado (`PERFORMANCE_METRICS.md`).
- [x] Auditoria de segurança de artefatos web concluída (`SECURITY_FRONTEND.md`).
- [x] Auditoria de acessibilidade WCAG 2.1 AA concluída (`ACCESSIBILITY_AUDIT.md`).
- [x] Internacionalização das telas P0 concluída (`Sprint_36.md`).
- [ ] Homologação final, fechamento de critérios globais e handoff (Sprint 40).

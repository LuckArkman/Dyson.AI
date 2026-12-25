# Sprint 09 — Legal (Terms, Privacy, Risk) + Consentimentos

## 1. Objetivo Executivo
Disponibilizar a documentação legal estática versionada (`v0`) cobrindo Termos de Uso, Política de Privacidade e Aviso de Riscos (A08) através de rotas públicas dedicadas (`/legal/*`), exigir consentimento explícito no formulário de cadastro de conta e disponibilizar links de acesso no rodapé (`LegalFooter`) da aplicação.

---

## 2. Escopo e Entregas

1. **Modelos e Conteúdo Legal Versionado (`v0`):**
   - Criação de `LegalDocument` e `LegalSection` (`lib/features/legal/legal_document.dart`) com estruturação tipada, slugs (`terms`, `privacy`, `risk`), resumos contextuais e versionamento `v0 (Preliminar)`.
   - Conteúdo de compliance e segurança alinhado à política de custódia segregada (*Client-Custody*), ausência de alavancagem/margem nesta fase e armazenamento seguro de JWT em memória volátil.

2. **Página de Documentação Legal (`LegalPage`):**
   - Componente visual responsivo (`lib/features/legal/legal_page.dart`) com estética glassmorphism em tons Slate e Gold.
   - Alternância dinâmica entre documentos através de chips selecionáveis (`Termos de Uso`, `Privacidade`, `Aviso de Riscos`).
   - Botão de retorno inteligente (`context.pop()` ou fallback para a raiz) e crachá destacado de versão `v0`.

3. **Guarda de Rotas Públicas no `GoRouter`:**
   - Atualização de `lib/app/router.dart` para incluir rotas `/legal` e `/legal/:slug`.
   - Permissão explícita de acesso irrestrito a visitantes não autenticados (`isLegalRoute`), garantindo que usuários possam ler os termos antes de realizar cadastro ou login.

4. **Consentimento Explícito no Cadastro (`RegisterPage`):**
   - Inclusão de checkbox obrigatório com chave `register_terms_checkbox`.
   - Texto rico com links clicáveis direcionando diretamente para `/legal/terms`, `/legal/privacy` e `/legal/risk`.
   - Bloqueio de submissão do formulário caso o usuário não tenha assinalado o aceite, exibindo mensagem de validação clara.

5. **Rodapé Reutilizável de Conformidade (`LegalFooter`):**
   - Componente `LegalFooter` (`lib/features/legal/legal_footer.dart`) exibindo copyright, links diretos para cada documento e identificador de versão legal.
   - Integrado de forma consistente no rodapé de `AppShell` (desktop e mobile), na `LoginPage` e na `RegisterPage`.

---

## 3. Arquivos Criados e Modificados

- `lib/features/legal/legal_document.dart`: Modelos de dados e conteúdo estático versionado (`v0`).
- `lib/features/legal/legal_page.dart`: Interface de leitura e navegação dos documentos legais.
- `lib/features/legal/legal_footer.dart`: Rodapé com links legais e versão.
- `lib/app/router.dart`: Registro das rotas `/legal` e `/legal/:slug` e liberação pública no Route Guard.
- `lib/features/auth/register_page.dart`: Inclusão do checkbox de aceite legal, validação e rodapé.
- `lib/features/auth/login_page.dart`: Inclusão do `LegalFooter`.
- `lib/ui/shell/app_shell.dart`: Inclusão do `LegalFooter` na base do corpo da aplicação.
- `test/features/legal/legal_page_test.dart`: Testes de acesso público, alternância de abas, links do footer e slug fallback.
- `test/features/auth/register_page_test.dart`: Testes de renderização do checkbox, bloqueio de submissão desmarcado e sucesso ao aceitar.
- `docs/LEGAL_V0.md`: Versão integral em markdown dos termos, privacidade e declaração de riscos.

---

## 4. Evidências de Teste e Qualidade

- **Análise Estática (`flutter analyze`):** 0 avisos, 0 erros (código 100% limpo).
- **Suíte de Testes Automatizados (`flutter test`):** 68 testes executados e aprovados (100% PASS).
- **Compilação Web (`flutter build web --release`):** Concluída com sucesso gerando bundle de produção otimizado.
- **Critério de Aceitação:** Links acessíveis no footer; rotas `/legal/*` abrem normalmente sem login; cadastro bloqueado até que o usuário aceite os termos.

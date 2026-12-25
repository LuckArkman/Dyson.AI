# Sprint 30 — Contatos / Address Book

## 1. Resumo Executivo

- **Objetivo:** Implementar o requisito **C01 (Contacts / Address Book)** com armazenamento local transparente e integração profunda com o fluxo de envio (**AC: Selecionar contato no send**).
- **Escopo:**
  1. Criação do modelo de domínio [`Contact`](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/frontend/lib/domain/contacts/contact.dart) com validação estrita de endereço EVM (`0x...` com 40 hexadecimais), serialização JSON e sementes institucionais.
  2. Implementação do storage cliente [`LocalContactStore`](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/frontend/lib/core/storage/local_contact_store.dart) com suporte a persistência in-memory/web, ordenação canônica (favoritos no topo, alfabético por nome) e operações completas de CRUD.
  3. Repositório e gerenciador reativo de estado [`ContactsRepository` & `ContactsNotifier`](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/frontend/lib/data/repositories/contacts_repository.dart) integrados ao Riverpod.
  4. Tela institucional [`ContactsPage`](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/frontend/lib/features/contacts/contacts_page.dart) sob a rota `/contacts`, com pesquisa em tempo real, filtro por favoritos, visualização em cards com Glassmorphism, cópia de endereço com 1 clique e botão "Enviar" rápido.
  5. Diálogo de cadastro e edição [`ContactFormDialog`](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/frontend/lib/features/contacts/widgets/contact_form_dialog.dart) com validação de campos obrigatórios e confirmação de exclusão.
  6. Modal seletor de contatos [`ContactPickerDialog`](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/frontend/lib/features/contacts/widgets/contact_picker_dialog.dart) acoplado diretamente ao campo de endereço de envio em [`SendPage`](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/frontend/lib/features/wallet/send_page.dart).
  7. Suporte a parâmetros `initialToAddress` e query parameter `/wallet/send?to=<address>` para preenchimento automático.
- **Status:** **Concluída com Sucesso (100% dos testes aprovados, build de produção validado).**
- **Critério de Aceitação Crítico (AC):** **Selecionar contato no send.** O botão `send_select_contact_button` abre o `ContactPickerDialog` e preenche de forma atômica e correta o campo de endereço de envio com o endereço EVM do contato escolhido.

---

## 2. Decisões de Arquitetura e Engenharia

### 2.1. Análise da Camada de API vs Armazenamento Local
- Uma inspeção minuciosa na solução do Orquestrador de Liquidez (:5001) e no Ledger RPC (:5097) confirmou a **inexistência de endpoints de backend para catálogo de contatos ou address book pessoal**.
- Essa diretriz é idêntica à do aplicativo mobile original (`wallet/lib/data/local/local_ledger.dart`), onde contatos são armazenados exclusivamente no dispositivo/cliente para proteger a privacidade do usuário (endereços frequentes e apelidos não transitam em servidores de terceiros).
- No Flutter Web, a camada [`LocalContactStore`](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/frontend/lib/core/storage/local_contact_store.dart) foi estruturada através do contrato `ContactStorage`, permitindo persistência em memória e cache local limpo com sementes padrão institucionais da DAI Chain para demonstração.

### 2.2. Integração no Fluxo de Envio (`SendPage`)
- O campo de destinatário em [`SendPage`](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/frontend/lib/features/wallet/send_page.dart) recebeu o botão de ação rápida:
  - `send_select_contact_button` com ícone de catálogo (`Icons.contacts_rounded`).
  - Ao ser clicado, exibe o `ContactPickerDialog`, permitindo busca instantânea e seleção do contato desejado com 1 toque.
  - Ao selecionar, fecha o diálogo e preenche o controlador de texto e o `SendNotifier` do Riverpod.

---

## 3. Matriz de Critérios de Aceitação (AC)

| Item | Critério Exigido | Status | Evidência nos Testes |
|---|---|---|---|
| **AC01** | **Selecionar contato no send:** Botão no campo de endereço abre `ContactPickerDialog` e preenche o endereço no formulário | **Aprovado** | `contact_send_integration_test.dart` (Test 1) |
| **AC02** | `SendPage` aceita `initialToAddress` vindo de rota (`/wallet/send?to=0x...`) e preenche o campo no carregamento | **Aprovado** | `contact_send_integration_test.dart` (Test 2) |
| **AC03** | CRUD: Criação de contato através do `ContactFormDialog` com validação de campos | **Aprovado** | `contacts_page_test.dart` (Test 4) |
| **AC04** | CRUD: Edição de contato existente alterando notas e status de favorito | **Aprovado** | `contacts_page_test.dart` (Test 5) |
| **AC05** | CRUD: Exclusão de contato com diálogo de confirmação | **Aprovado** | `contacts_page_test.dart` (Test 6) |
| **AC06** | Ordenação canônica: favoritos fixados no topo seguidos por ordem alfabética | **Aprovado** | `contacts_repository_test.dart` (Test 6) |
| **AC07** | Barra de busca em tempo real filtra por nome, endereço e notas | **Aprovado** | `contacts_page_test.dart` (Test 2) |
| **AC08** | Botão "Enviar" no card do contato redireciona para `/wallet/send?to=<address>` | **Aprovado** | `contacts_page_test.dart` (Test 7) |

---

## 4. Testes e Qualidade

- **Testes Unitários de Domínio e Repositório:**
  - Arquivo: [`test/data/contacts_repository_test.dart`](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/frontend/test/data/contacts_repository_test.dart)
  - Resultado: **10/10 testes aprovados (100%)**.
- **Testes de Widgets da Página de Contatos:**
  - Arquivo: [`test/features/contacts/contacts_page_test.dart`](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/frontend/test/features/contacts/contacts_page_test.dart)
  - Resultado: **7/7 testes aprovados (100%)**.
- **Testes de Integração AC (Send + Contacts):**
  - Arquivo: [`test/features/contacts/contact_send_integration_test.dart`](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/frontend/test/features/contacts/contact_send_integration_test.dart)
  - Resultado: **2/2 testes aprovados (100%)**.
- **Regressão Global:**
  - Total de testes no front-end: **311/311 testes aprovados (100% de sucesso)**.
- **Análise Estática (`flutter analyze`):**
  - Resultado: **No issues found! (0 warnings, 0 errors)**.
- **Compilação Release Web (`flutter build web --release`):**
  - Resultado: Compilado com sucesso.

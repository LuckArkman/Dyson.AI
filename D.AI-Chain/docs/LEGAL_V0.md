# Documentação Legal e Conformidade — Versão v0 (Preliminar)

> **Status:** Versão preliminar operacional (`v0`) elaborada para suporte às interfaces web do ecossistema Aethom / DAI Chain, válida até homologação final pelo time jurídico/compliance.

---

## 1. Termos de Uso do Ecossistema DAI Chain (`/legal/terms`)

### 1.1 Objeto e Aceitação
Ao acessar, criar conta ou transacionar através da interface web `daichain_web`, o usuário declara expressa ciência e adesão integral aos presentes Termos de Uso. O ecossistema compreende nós validadores, orquestrador de serviços e contratos inteligentes da DAI Chain.

### 1.2 Natureza da Conta e Custódia Segregada (*Client-Custody*)
1. A conta de acesso via e-mail e senha gera uma sessão autenticada com token JWT emitida pelo Orquestrador institucional.
2. A identidade web **não possui custódia** sobre os fundos ou chaves criptográficas da carteira descentralizada.
3. Nenhuma chave privada é mantida, salva em armazenamento persistente de navegador (`localStorage`) ou transmitida em cleartext.
4. O usuário é o detentor exclusivo da custódia de seus ativos e das palavras-semente (*seed phrase*).

### 1.3 Responsabilidades do Usuário
O usuário compromete-se a:
- Fornecer informações verídicas no cadastro de sua conta.
- Não utilizar a plataforma para atividades ilícitas, incluindo, mas não se limitando a, financiamento ao terrorismo, lavagem de capitais ou evasão de sanções econômicas internacionais.
- Não submeter scripts maliciosos ou tentar explorar vulnerabilidades nos nós ou interfaces.

### 1.4 Transações em Blockchain e Irreversibilidade
O usuário reconhece que as transações na DAI Chain possuem execução descentralizada e imutável. Uma vez incluída e confirmada em bloco, a transação não pode ser desfeita, cancelada ou estornada pela equipe da DAI Chain.

---

## 2. Política de Privacidade e Proteção de Dados (`/legal/privacy`)

### 2.1 Minimização e Coleta de Dados
A DAI Chain adota o princípio de privacidade por design (*Privacy by Design*):
- **Dados Coletados:** E-mail cadastral, nome informado e endereço público da carteira DAI Chain.
- **Dados Estritamente Omitidos:** Chaves privadas, seeds, dados bancários e dados sensíveis desnecessários para a operação da rede.

### 2.2 Tratamento e Armazenamento em Memória
Para mitigar riscos de sequestro de sessão e ataques de Cross-Site Scripting (XSS), o token JWT de autorização é armazenado estritamente em memória volátil de execução da aplicação.

### 2.3 Ledger Público
As movimentações e saldos vinculados a endereços públicos da blockchain são dados públicos e descentralizados, intrínsecos à arquitetura da tecnologia de registro distribuído.

### 2.4 Direitos do Titular (LGPD e Regulamentações Aplicáveis)
O usuário tem direito a:
- Confirmar a existência de tratamento de seus dados cadastrais.
- Acessar e corrigir seus dados via painel de perfil (`/profile`).
- Solicitar a desativação da sua conta de acesso do Orquestrador.

---

## 3. Declaração e Aviso de Riscos de Ativos Digitais (`/legal/risk`)

### 3.1 Volatilidade de Mercado
Tokens utilitários, DTC e criptoativos em geral apresentam elevado grau de volatilidade de preços, podendo sofrer desvalorizações bruscas ou perda total do valor de mercado.

### 3.2 Inexistência de Promessa de Rendimento
Nenhuma funcionalidade da DAI Chain, incluindo gráficos, interfaces de trade ou estimativas de taxa, constitui consultoria financeira, aconselhamento de investimentos ou promessa de rentabilidade garantida.

### 3.3 Não Oferta de Alavancagem ou Margem nesta Fase
O módulo de negociação da plataforma opera exclusivamente na modalidade de liquidação à vista (*spot*). A DAI Chain **não** oferece nesta fase produtos alavancados, contratos derivativos ou empréstimos de margem sem as respectivas aprovações regulatórias.

### 3.4 Riscos Tecnológicos e Operacionais
O usuário reconhece estar ciente dos riscos tecnológicos inerentes a redes ponto a ponto, incluindo eventuais congestionamentos de tráfego, falhas de conectividade de nós RPC ou variações nas taxas de gás da rede.

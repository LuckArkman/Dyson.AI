class LegalSection {
  const LegalSection({
    required this.title,
    required this.content,
  });

  final String title;
  final String content;
}

class LegalDocument {
  const LegalDocument({
    required this.slug,
    required this.title,
    required this.shortTitle,
    required this.version,
    required this.lastUpdated,
    required this.summary,
    required this.sections,
  });

  final String slug;
  final String title;
  final String shortTitle;
  final String version;
  final String lastUpdated;
  final String summary;
  final List<LegalSection> sections;

  static const LegalDocument terms = LegalDocument(
    slug: 'terms',
    title: 'Termos de Uso do Ecossistema DAI Chain',
    shortTitle: 'Termos de Uso',
    version: 'v0 (Preliminar)',
    lastUpdated: 'Outubro de 2026',
    summary:
        'Estes Termos de Uso regulam o acesso e a utilização dos serviços, interfaces e contratos inteligentes da DAI Chain e da linha de produtos Aethom.',
    sections: [
      LegalSection(
        title: '1. Objeto e Aceitação',
        content:
            'Ao acessar ou utilizar a interface Web da DAI Chain, o usuário concorda expressamente com os presentes Termos de Uso. Caso não concorde com qualquer disposição aqui estipulada, o usuário deverá cessar imediatamente o uso da plataforma.',
      ),
      LegalSection(
        title: '2. Natureza da Conta e Custódia Segregada',
        content:
            'A DAI Chain opera sob a política de custódia segregada (Client-Custody). A conta de acesso web baseada em JWT não detém, não armazena e não tem acesso às chaves privadas dos usuários. O usuário é o único e exclusivo responsável pela salvaguarda de suas credenciais, chaves criptográficas e frases de recuperação.',
      ),
      LegalSection(
        title: '3. Responsabilidades e Uso Adequado',
        content:
            'É terminantemente vedada a utilização da plataforma para quaisquer finalidades ilícitas, lavagem de dinheiro, evasão de sanções, ataques cibernéticos ou engenharia reversa não autorizada dos nós e protocolos descentralizados da rede.',
      ),
      LegalSection(
        title: '4. Transações na Rede e Irreversibilidade',
        content:
            'O usuário reconhece que as transações enviadas à DAI Chain são processadas pela rede descentralizada e, uma vez mineradas ou confirmadas no bloco, tornam-se definitivas e irreversíveis.',
      ),
      LegalSection(
        title: '5. Modificações e Vigência',
        content:
            'Estes termos podem ser atualizados periodicamente para refletir evoluções tecnológicas, regulatórias ou de governança do ecossistema. Alterações materiais serão notificadas na interface da plataforma.',
      ),
    ],
  );

  static const LegalDocument privacy = LegalDocument(
    slug: 'privacy',
    title: 'Política de Privacidade e Proteção de Dados',
    shortTitle: 'Privacidade',
    version: 'v0 (Preliminar)',
    lastUpdated: 'Outubro de 2026',
    summary:
        'Esta Política detalha como tratamos dados cadastrais, garantindo privacidade, soberania digital e estrita conformidade com as diretrizes de segurança da informação.',
    sections: [
      LegalSection(
        title: '1. Coleta Mínima de Informações',
        content:
            'A plataforma adota o princípio de minimização de dados: coletamos apenas o endereço de e-mail e nome cadastral informados no registro para emissão de sessão autenticada. Nenhuma chave privada ou frase mnemônica é coletada ou transmitida aos nossos servidores.',
      ),
      LegalSection(
        title: '2. Armazenamento em Memória e Segurança Web',
        content:
            'O token de autenticação (JWT) é mantido exclusivamente em memória volátil durante a execução da aba do navegador. Evitamos deliberadamente o armazenamento persistente em localStorage para mitigar riscos de ataques XSS.',
      ),
      LegalSection(
        title: '3. Transparência na Blockchain',
        content:
            'Transações realizadas na DAI Chain são registradas publicamente no ledger distribuído. Endereços públicos de carteira e saldos são acessíveis por qualquer nó da rede, dada a natureza pública e verificável da blockchain.',
      ),
      LegalSection(
        title: '4. Compartilhamento e Terceiros',
        content:
            'Não comercializamos, licenciamos ou compartilhamos dados pessoais com terceiros para fins de marketing ou publicidade direcionada. Informações são processadas estritamente pelo Orquestrador institucional.',
      ),
      LegalSection(
        title: '5. Direitos do Titular de Dados',
        content:
            'O usuário possui o direito de consultar, atualizar ou requerer a exclusão de seus dados cadastrais através do painel de perfil ou mediante contato com a equipe de governança e privacidade.',
      ),
    ],
  );

  static const LegalDocument risk = LegalDocument(
    slug: 'risk',
    title: 'Declaração e Aviso de Riscos de Ativos Digitais',
    shortTitle: 'Aviso de Riscos',
    version: 'v0 (Preliminar)',
    lastUpdated: 'Outubro de 2026',
    summary:
        'Aviso formal obrigatório sobre a volatilidade, natureza experimental e riscos associados a ativos criptográficos e redes descentralizadas.',
    sections: [
      LegalSection(
        title: '1. Volatilidade e Variação de Preços',
        content:
            'Ativos digitais e tokens da rede DAI Chain (incluindo DTC e tokens utilitários) estão sujeitos a severas oscilações de mercado decorrentes de fatores macroeconômicos, liquidez, demanda e sentimento de mercado.',
      ),
      LegalSection(
        title: '2. Riscos Tecnológicos e de Rede',
        content:
            'A interação com contratos inteligentes, pontes e nós validadores envolve riscos de latência de rede, bifurcações (hard forks) ou interrupções temporárias de consenso.',
      ),
      LegalSection(
        title: '3. Ausência de Garantia ou Consultoria Financeira',
        content:
            'Nenhuma informação contida na plataforma, gráficos de mercado ou materiais explicativos constitui recomendação de investimento, consultoria jurídica ou promessa de retorno financeiro.',
      ),
      LegalSection(
        title: '4. Não Suporte a Margem ou Alavancagem nesta Fase',
        content:
            'A plataforma opera atualmente apenas com liquidação direta de mercado (spot). Operações de derivativos, margem ou alavancagem não são disponibilizadas sem a devida licença e adequação regulatória.',
      ),
      LegalSection(
        title: '5. Responsabilidade Exclusiva do Usuário',
        content:
            'Ao operar na rede, o usuário declara ter pleno conhecimento técnico e financeiro sobre os riscos inerentes a ecossistemas blockchain e assume integral responsabilidade por suas transações.',
      ),
    ],
  );

  static List<LegalDocument> get all => [terms, privacy, risk];

  static LegalDocument fromSlug(String? slug) {
    if (slug == null) return terms;
    return all.firstWhere(
      (doc) => doc.slug.toLowerCase() == slug.toLowerCase(),
      orElse: () => terms,
    );
  }
}

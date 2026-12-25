import 'package:equatable/equatable.dart';

/// Modelo de item do FAQ (C04 • Sprint 32).
class FaqItem extends Equatable {
  const FaqItem({
    required this.id,
    required this.category,
    required this.question,
    required this.answer,
  });

  final String id;
  final String category;
  final String question;
  final String answer;

  @override
  List<Object?> get props => [id, category, question, answer];
}

/// Catálogo institucional de perguntas e respostas frequentes (FAQ).
class FaqCatalog {
  static const List<FaqItem> items = [
    // 1. Geral & DAI Chain
    FaqItem(
      id: 'faq-01',
      category: 'Geral & Rede',
      question: 'O que é a rede DAI Chain e o token DTC?',
      answer:
          'A DAI Chain (Aethom) é uma rede blockchain soberana de consenso Proof of Authority (PoA) de alto desempenho, compatível com a Ethereum Virtual Machine (EVM, Chain ID 0xAE7 / 2791). O DTC (DAI Token Coin) é o ativo nativo de liquidação, governança e utilidade dentro da plataforma.',
    ),
    FaqItem(
      id: 'faq-02',
      category: 'Geral & Rede',
      question: 'Quais são as taxas de rede e tempo de finalidade?',
      answer:
          'A rede foi desenhada para operação institucional com tempo de bloco em torno de 2 a 3 segundos e finalidade determinística. As taxas para transferências nativas e operações autorizadas são altamente reduzidas ou subsidiadas pela governança do consórcio.',
    ),

    // 2. Carteira & Chaves
    FaqItem(
      id: 'faq-03',
      category: 'Carteira & Chaves',
      question: 'Quais modos de carteira são suportados?',
      answer:
          'A DAI Chain Web suporta três modos principais: (1) Carteira Custodial do Nó, gerenciada com segurança pelo Orquestrador com chaves nunca expostas no front-end; (2) Extensão Web3 Injetada, como MetaMask, Rabby ou Coinbase Wallet; e (3) Modo Watch-Only conectado para monitoramento de qualquer endereço EVM público.',
    ),
    FaqItem(
      id: 'faq-04',
      category: 'Carteira & Chaves',
      question: 'Como funciona a segurança e o armazenamento do JWT?',
      answer:
          'Para mitigar ataques XSS e vazamento de credenciais, o token de autenticação JWT é mantido estritamente em memória volátil da aba ativa, não sendo gravado em localStorage persistente.',
    ),

    // 3. Negociação Spot & Mercado
    FaqItem(
      id: 'faq-05',
      category: 'Negociação Spot',
      question: 'Como funciona a negociação no Marketplace?',
      answer:
          'O módulo de negociação da DAI Chain opera exclusivamente com liquidação spot bilateral a mercado (Market Buy e Market Sell). O livro de ofertas do Orquestrador garante a execução contra reservas de liquidez aprovadas.',
    ),
    FaqItem(
      id: 'faq-06',
      category: 'Negociação Spot',
      question: 'A plataforma oferece alavancagem, margem ou contratos futuros?',
      answer:
          'Não. Em estrita conformidade com o parecer regulatório de produto (ADR_FOREX_SCOPE.md), a plataforma não suporta alavancagem, contratos futuros nem margem. Todas as ordens são 100% lastreadas e spot.',
    ),

    // 4. Contatos & Endereços
    FaqItem(
      id: 'faq-07',
      category: 'Contatos & Segurança',
      question: 'Como funciona o catálogo de contatos (Address Book)?',
      answer:
          'O catálogo de contatos permite salvar apelidos para endereços EVM frequentes. Os contatos são mantidos localmente no navegador para preservar sua privacidade e podem ser selecionados com 1 toque diretamente no formulário de envio de fundos.',
    ),
    FaqItem(
      id: 'faq-08',
      category: 'Contatos & Segurança',
      question: 'Como ativar a Autenticação de Dois Fatores (MFA)?',
      answer:
          'Você pode acessar a seção de configurações ou a rota de segurança para configurar seu autenticador TOTP (Google Authenticator, Authy, etc.), garantindo uma camada extra de proteção nas suas sessões do Orquestrador.',
    ),
  ];

  static List<String> get categories => [
        'Todas',
        'Geral & Rede',
        'Carteira & Chaves',
        'Negociação Spot',
        'Contatos & Segurança',
      ];

  /// Filtra as perguntas por texto de busca e por categoria.
  static List<FaqItem> filter({String query = '', String category = 'Todas'}) {
    return items.where((item) {
      final matchesCategory =
          category == 'Todas' || category == 'Todos' || item.category == category;
      final q = query.trim().toLowerCase();
      final matchesQuery = q.isEmpty ||
          item.question.toLowerCase().contains(q) ||
          item.answer.toLowerCase().contains(q);
      return matchesCategory && matchesQuery;
    }).toList();
  }
}

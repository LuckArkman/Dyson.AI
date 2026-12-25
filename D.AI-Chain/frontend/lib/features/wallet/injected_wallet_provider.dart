import 'dart:async';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../core/errors/app_exception.dart';

/// Interface abstrata para provedores Web3 injetados no navegador (EIP-1193: window.ethereum).
abstract class InjectedWalletProvider {
  /// Retorna `true` se uma extensão de carteira compatível (MetaMask, Rabby, Brave) estiver disponível.
  bool get isAvailable;

  /// Solicita conexão ao usuário através de `eth_requestAccounts`.
  /// Retorna o endereço selecionado em caso de aprovação.
  Future<String?> connect();

  /// Obtém o Chain ID ativo reportado pela carteira através de `eth_chainId`.
  Future<String?> getChainId();

  /// Solicita a assinatura de uma mensagem UTF-8 via `personal_sign` (PoC de assinatura EIP-191).
  /// Retorna a assinatura criptográfica em formato hexadecimal (0x...).
  Future<String?> signMessage(String message, String address);

  /// Solicita alteração da rede ativa na carteira para o Chain ID fornecido.
  Future<bool> switchChain(String chainIdHex);
}

/// Adaptador padrão seguro para ambientes não-web ou navegadores sem extensão instalada.
class NoopInjectedWalletAdapter implements InjectedWalletProvider {
  const NoopInjectedWalletAdapter();

  @override
  bool get isAvailable => false;

  @override
  Future<String?> connect() async {
    throw ApiException(
      'Nenhuma carteira Web3 injetada (MetaMask, Rabby ou Brave) foi detectada no navegador.',
      code: 'no_injected_provider',
    );
  }

  @override
  Future<String?> getChainId() async => null;

  @override
  Future<String?> signMessage(String message, String address) async {
    throw ApiException(
      'Não é possível assinar: provedor Web3 injetado indisponível.',
      code: 'no_injected_provider',
    );
  }

  @override
  Future<bool> switchChain(String chainIdHex) async => false;
}

/// Adaptador simulado configurável para testes unitários e de widgets (Spike Sprint 12).
class MockInjectedWalletAdapter implements InjectedWalletProvider {
  MockInjectedWalletAdapter({
    this.available = true,
    this.mockAddress = '0x71C634C2447934366130ef50c1E21980327f3B29',
    this.mockChainId = '0xAE7',
    this.mockSignature =
        '0x304502210089ac6f0e4b85c8e0e1d5a7d9b4c6e8f1a2b3c4d5e6f7a8b9c0d1e2f3a4b5c6d70220',
    this.shouldReject = false,
  });

  bool available;
  String? mockAddress;
  String? mockChainId;
  String? mockSignature;
  bool shouldReject;

  @override
  bool get isAvailable => available;

  @override
  Future<String?> connect() async {
    if (!available) {
      throw ApiException(
        'Nenhuma carteira Web3 injetada detectada.',
        code: 'no_injected_provider',
      );
    }
    if (shouldReject) {
      throw ApiException(
        'Solicitação de conexão rejeitada pelo usuário (Erro 4001).',
        code: 'user_rejected',
      );
    }
    return mockAddress;
  }

  @override
  Future<String?> getChainId() async => mockChainId;

  @override
  Future<String?> signMessage(String message, String address) async {
    if (!available) {
      throw ApiException('Provedor Web3 indisponível.', code: 'no_injected_provider');
    }
    if (shouldReject) {
      throw ApiException(
        'Assinatura de mensagem cancelada pelo usuário (Erro 4001).',
        code: 'user_rejected',
      );
    }
    return mockSignature;
  }

  @override
  Future<bool> switchChain(String chainIdHex) async {
    if (shouldReject) return false;
    mockChainId = chainIdHex;
    return true;
  }
}

/// Provedor Riverpod para a instância do InjectedWalletProvider.
final injectedWalletProvider = Provider<InjectedWalletProvider>((ref) {
  // Em testes ou ambientes sem suporte nativo Web, usa o NoopAdapter
  // (Pode ser sobrescrito com MockInjectedWalletAdapter em testes de widgets)
  return const NoopInjectedWalletAdapter();
});

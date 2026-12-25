import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../core/errors/app_exception.dart';
import '../../core/logging/app_logger.dart';
import '../../domain/auth/auth_state.dart';
import '../../domain/wallet/wallet_state.dart';
import '../../features/wallet/injected_wallet_provider.dart';
import '../network/orquestrador_api.dart';
import 'auth_repository.dart';

/// Repositório para operações de Carteira Web (W01).
/// Garante que nenhuma chave privada permaneça no estado ou seja manipulada no frontend.
class WalletRepository {
  WalletRepository({
    OrquestradorApi? api,
    AppLogger? logger,
  })  : _api = api ?? OrquestradorApi(),
        _logger = logger ?? AppLogger(name: 'WalletRepository');

  final OrquestradorApi _api;
  final AppLogger _logger;

  static final RegExp _ethereumAddressRegex = RegExp(r'^0x[a-fA-F0-9]{40}$');

  /// Valida se uma string é um endereço público Ethereum / DAI Chain válido (0x + 40 hex).
  bool isValidAddress(String? address) {
    if (address == null) return false;
    return _ethereumAddressRegex.hasMatch(address.trim());
  }

  /// Cria uma carteira custodial no nó do Orquestrador através de POST /Wallet/create.
  /// Aplica sanitização profunda (stripPrivateKeys) para assegurar que a privateKey
  /// seja descartada antes de atingir qualquer camada de apresentação ou estado.
  Future<Map<String, dynamic>> createWallet() async {
    _logger.info('Solicitando criação de carteira custodial ao Orquestrador...');

    final rawResponse = await _api.createWallet();

    // Sanitização e garantia explícita de ausência de chaves privadas
    final cleaned = OrquestradorApi.stripPrivateKeys(rawResponse);
    final result = cleaned is Map<String, dynamic>
        ? Map<String, dynamic>.from(cleaned)
        : <String, dynamic>{'data': cleaned};

    // Remove preventivamente qualquer chave sensível remanescente
    result.remove('privateKey');
    result.remove('PrivateKey');
    result.remove('private_key');
    result.remove('secret');
    result.remove('seed');

    _logger.info('Carteira criada com sucesso. Endereço público sanitizado obtido.');
    return result;
  }
}

/// Notifier que gerencia o estado da carteira na Web (W01 • Sprint 11 e 12).
class WalletNotifier extends StateNotifier<WalletState> {
  WalletNotifier(
    this._repository, [
    Ref? ref,
    InjectedWalletProvider? injectedProvider,
  ])  : _ref = ref,
        _injectedProvider = injectedProvider,
        super(const WalletState()) {
    if (ref != null) {
      // Sincroniza estado inicial se o usuário da sessão já tiver uma carteira cadastrada
      final authState = ref.read(authStateProvider);
      _syncFromAuth(authState);

      ref.listen<AuthState>(authStateProvider, (prev, next) {
        _syncFromAuth(next);
      });
    }
  }

  final WalletRepository _repository;
  final Ref? _ref;
  final InjectedWalletProvider? _injectedProvider;

  InjectedWalletProvider get _injected {
    if (_injectedProvider != null) return _injectedProvider;
    if (_ref != null) return _ref.read(injectedWalletProvider);
    return const NoopInjectedWalletAdapter();
  }

  void _syncFromAuth(AuthState authState) {
    if (authState.isAuthenticated && authState.user != null) {
      final user = authState.user!;
      final existingAddress = user['WalletAddress'] ??
          user['walletAddress'] ??
          user['address'] ??
          user['PublicKey'] ??
          user['publicKey'];

      if (existingAddress is String &&
          existingAddress.isNotEmpty &&
          (state.address == null || state.address != existingAddress)) {
        state = state.copyWith(
          address: existingAddress,
          publicKey: existingAddress,
          mode: WalletMode.custodial,
        );
      }
    } else if (!authState.isAuthenticated && state.mode == WalletMode.custodial) {
      state = const WalletState();
    }
  }

  /// Cria carteira custodial server-side via Orquestrador.
  Future<bool> createCustodialWallet() async {
    state = state.copyWith(isLoading: true, clearError: true, clearSuccess: true);

    try {
      final response = await _repository.createWallet();

      // Extrai o endereço / public key retornado
      final address = response['address'] ??
          response['Address'] ??
          response['publicKey'] ??
          response['PublicKey'] ??
          response['walletAddress'] ??
          response['WalletAddress'];

      if (address == null || address.toString().isEmpty) {
        throw ApiException(
          'O Orquestrador não retornou um endereço público de carteira válido.',
          code: 'invalid_wallet_response',
        );
      }

      state = state.copyWith(
        isLoading: false,
        address: address.toString(),
        publicKey: address.toString(),
        mode: WalletMode.custodial,
        successMessage: 'Carteira custodial criada com sucesso!',
      );
      return true;
    } on ApiException catch (e) {
      state = state.copyWith(
        isLoading: false,
        errorMessage: e.message,
      );
      return false;
    } catch (e) {
      state = state.copyWith(
        isLoading: false,
        errorMessage: 'Falha inesperada ao criar carteira: $e',
      );
      return false;
    }
  }

  /// Conecta um endereço EVM externo já existente (modo watch-only / address binding).
  bool connectExternalAddress(String address) {
    final clean = address.trim();
    if (!_repository.isValidAddress(clean)) {
      state = state.copyWith(
        errorMessage: 'Endereço inválido. Deve começar com 0x e conter 40 caracteres hexadecimais.',
        clearSuccess: true,
      );
      return false;
    }

    state = state.copyWith(
      address: clean,
      publicKey: clean,
      mode: WalletMode.connected,
      clearError: true,
      successMessage: 'Endereço conectado com sucesso!',
    );
    return true;
  }

  /// Conecta via provedor Web3 injetado no navegador (MetaMask, Rabby, Brave - Sprint 12).
  Future<bool> connectInjectedWallet() async {
    state = state.copyWith(isLoading: true, clearError: true, clearSuccess: true);

    try {
      if (!_injected.isAvailable) {
        throw ApiException(
          'Nenhuma extensão de carteira Web3 (MetaMask/Rabby/Brave) foi detectada no navegador.',
          code: 'no_injected_provider',
        );
      }

      final address = await _injected.connect();
      if (address == null || address.isEmpty) {
        throw ApiException(
          'Conexão com a carteira cancelada pelo usuário.',
          code: 'user_cancelled',
        );
      }

      final chainId = await _injected.getChainId();

      state = state.copyWith(
        isLoading: false,
        address: address,
        publicKey: address,
        chainId: chainId,
        mode: WalletMode.injected,
        successMessage: 'MetaMask / Provedor Web3 conectado com sucesso!',
      );
      return true;
    } on ApiException catch (e) {
      state = state.copyWith(
        isLoading: false,
        errorMessage: e.message,
      );
      return false;
    } catch (e) {
      state = state.copyWith(
        isLoading: false,
        errorMessage: 'Erro inesperado ao conectar provedor injetado: $e',
      );
      return false;
    }
  }

  /// Assina uma mensagem UTF-8 via provedor injetado (PoC de assinatura EIP-191 - Sprint 12).
  Future<String?> signMessage(String message) async {
    if (!state.isInjected || state.address == null) {
      state = state.copyWith(
        errorMessage: 'Apenas carteiras conectadas via MetaMask podem assinar mensagens.',
      );
      return null;
    }

    state = state.copyWith(isSigning: true, clearError: true, clearSuccess: true);

    try {
      final signature = await _injected.signMessage(message, state.address!);
      state = state.copyWith(
        isSigning: false,
        lastSignature: signature,
        successMessage: 'Mensagem assinada com sucesso via MetaMask!',
      );
      return signature;
    } on ApiException catch (e) {
      state = state.copyWith(
        isSigning: false,
        errorMessage: e.message,
      );
      return null;
    } catch (e) {
      state = state.copyWith(
        isSigning: false,
        errorMessage: 'Falha na assinatura: $e',
      );
      return null;
    }
  }

  /// Desconecta a carteira ativa atual na sessão do cliente.
  void disconnectWallet() {
    state = const WalletState(
      mode: WalletMode.none,
      successMessage: 'Carteira desconectada com sucesso.',
    );
  }

  void clearMessages() {
    state = state.copyWith(clearError: true, clearSuccess: true);
  }
}

// Provedores Riverpod

final walletRepositoryProvider = Provider<WalletRepository>((ref) {
  final api = ref.watch(orquestradorApiProvider);
  return WalletRepository(api: api);
});

final walletStateProvider =
    StateNotifierProvider<WalletNotifier, WalletState>((ref) {
  final repo = ref.watch(walletRepositoryProvider);
  return WalletNotifier(repo, ref);
});

import 'package:equatable/equatable.dart';

/// Modo de operação e custódia da carteira no ecossistema Web (Sprint 11 e 12).
enum WalletMode {
  /// Nenhuma carteira ativa no momento
  none,

  /// Carteira criada via Orquestrador (custódia server-side no nó, stripPrivateKeys aplicado)
  custodial,

  /// Endereço EVM público vinculado manualmente pelo usuário (watch-only / address binding)
  connected,

  /// Carteira externa conectada via extensão Web3 injetada (MetaMask, Rabby, Brave - EIP-1193)
  injected,
}

/// Estado imutável do módulo de Carteira Web (W01 • Sprint 11/12).
class WalletState extends Equatable {
  const WalletState({
    this.address,
    this.publicKey,
    this.mode = WalletMode.none,
    this.isLoading = false,
    this.isSigning = false,
    this.chainId,
    this.lastSignature,
    this.errorMessage,
    this.successMessage,
  });

  final String? address;
  final String? publicKey;
  final WalletMode mode;
  final bool isLoading;
  final bool isSigning;
  final String? chainId;
  final String? lastSignature;
  final String? errorMessage;
  final String? successMessage;

  bool get hasWallet => address != null && address!.isNotEmpty;
  bool get isInjected => mode == WalletMode.injected;

  /// Retorna o endereço formatado no padrão truncado legível: `0x1234...5678`.
  String get truncatedAddress {
    if (address == null || address!.isEmpty) return '';
    if (address!.length <= 12) return address!;
    return '${address!.substring(0, 6)}...${address!.substring(address!.length - 4)}';
  }

  WalletState copyWith({
    String? address,
    String? publicKey,
    WalletMode? mode,
    bool? isLoading,
    bool? isSigning,
    String? chainId,
    String? lastSignature,
    String? errorMessage,
    String? successMessage,
    bool clearError = false,
    bool clearSuccess = false,
    bool clearSignature = false,
  }) {
    return WalletState(
      address: address ?? this.address,
      publicKey: publicKey ?? this.publicKey,
      mode: mode ?? this.mode,
      isLoading: isLoading ?? this.isLoading,
      isSigning: isSigning ?? this.isSigning,
      chainId: chainId ?? this.chainId,
      lastSignature: clearSignature ? null : (lastSignature ?? this.lastSignature),
      errorMessage: clearError ? null : (errorMessage ?? this.errorMessage),
      successMessage: clearSuccess ? null : (successMessage ?? this.successMessage),
    );
  }

  @override
  List<Object?> get props => [
        address,
        publicKey,
        mode,
        isLoading,
        isSigning,
        chainId,
        lastSignature,
        errorMessage,
        successMessage,
      ];
}

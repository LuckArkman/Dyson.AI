import 'package:equatable/equatable.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../core/errors/app_exception.dart';
import '../../core/logging/app_logger.dart';
import '../../domain/nft/nft_item.dart';
import '../network/chain_api.dart';

/// Estado da Galeria de NFTs da carteira (C08 • Sprint 33).
class NftGalleryState extends Equatable {
  const NftGalleryState({
    this.isLoading = false,
    this.items = const [],
    this.isApiDown = false,
    this.errorMessage,
    this.currentWalletAddress,
  });

  final bool isLoading;
  final List<NftItem> items;
  final bool isApiDown;
  final String? errorMessage;
  final String? currentWalletAddress;

  bool get isEmpty => !isLoading && items.isEmpty && !isApiDown;
  bool get hasError => errorMessage != null && errorMessage!.isNotEmpty;

  NftGalleryState copyWith({
    bool? isLoading,
    List<NftItem>? items,
    bool? isApiDown,
    String? errorMessage,
    String? currentWalletAddress,
  }) {
    return NftGalleryState(
      isLoading: isLoading ?? this.isLoading,
      items: items ?? this.items,
      isApiDown: isApiDown ?? this.isApiDown,
      errorMessage: errorMessage,
      currentWalletAddress: currentWalletAddress ?? this.currentWalletAddress,
    );
  }

  @override
  List<Object?> get props => [
        isLoading,
        items,
        isApiDown,
        errorMessage,
        currentWalletAddress,
      ];
}

/// Notifier que gerencia a busca, paginação e resiliência da galeria de NFTs.
class NftGalleryNotifier extends StateNotifier<NftGalleryState> {
  NftGalleryNotifier({
    required this.api,
    AppLogger? logger,
  })  : _logger = logger ?? AppLogger(name: 'NftGalleryNotifier'),
        super(const NftGalleryState());

  final ChainApi api;
  final AppLogger _logger;

  /// Carrega os NFTs da carteira indicada com tolerância a falhas na API.
  /// AC Sprint 33: A galeria não crasha mesmo com o nó / API (:5097) fora do ar.
  Future<void> loadWalletNfts(String walletAddress) async {
    final clean = walletAddress.trim();
    if (clean.isEmpty) {
      state = state.copyWith(
        isLoading: false,
        items: const [],
        isApiDown: false,
        errorMessage: null,
        currentWalletAddress: '',
      );
      return;
    }

    state = state.copyWith(
      isLoading: true,
      currentWalletAddress: clean,
      errorMessage: null,
      isApiDown: false,
    );

    try {
      final items = await api.getWalletNfts(clean);
      state = state.copyWith(
        isLoading: false,
        items: items,
        isApiDown: false,
        errorMessage: null,
      );
      _logger.info('Carregados ${items.length} NFTs para a carteira $clean');
    } on NetworkException catch (e) {
      _logger.warning('API da chain indisponível ao carregar NFTs: ${e.message}');
      state = state.copyWith(
        isLoading: false,
        items: const [],
        isApiDown: true,
        errorMessage: 'Nó da rede offline ou inacessível (:5097). Verifique a conexão com a rede.',
      );
    } on ApiException catch (e) {
      _logger.warning('Erro da API ao carregar NFTs: ${e.message}');
      state = state.copyWith(
        isLoading: false,
        items: const [],
        isApiDown: false,
        errorMessage: e.message,
      );
    } catch (e) {
      _logger.error('Erro desconhecido ao carregar NFTs: $e');
      state = state.copyWith(
        isLoading: false,
        items: const [],
        isApiDown: true,
        errorMessage: 'Não foi possível carregar os NFTs da carteira no momento.',
      );
    }
  }

  /// Recarrega os NFTs da carteira ativa.
  Future<void> refresh() async {
    final addr = state.currentWalletAddress;
    if (addr != null && addr.isNotEmpty) {
      await loadWalletNfts(addr);
    }
  }
}

/// Provedor global para o estado da Galeria de NFTs.
final nftGalleryProvider =
    StateNotifierProvider<NftGalleryNotifier, NftGalleryState>((ref) {
  final api = ref.watch(chainApiProvider);
  return NftGalleryNotifier(api: api);
});

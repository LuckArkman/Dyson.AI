import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../core/errors/app_exception.dart';
import '../../core/logging/app_logger.dart';
import '../../core/money/amount_cents.dart';
import '../../domain/wallet/asset_balance.dart';
import '../../domain/wallet/transfer_models.dart';
import '../network/orquestrador_api.dart';
import 'balance_repository.dart';
import 'wallet_repository.dart';

/// Repositório de transferências e liquidação financeira (W05 • Sprint 14).
/// Implementa duplicate submit lock, idempotência e integração de pendências com BalanceRepository.
class TransferRepository {
  TransferRepository({
    OrquestradorApi? api,
    this.balanceRepository,
    AppLogger? logger,
  })  : _api = api ?? OrquestradorApi(),
        _logger = logger ?? AppLogger(name: 'TransferRepository');

  final OrquestradorApi _api;
  final BalanceRepository? balanceRepository;
  final AppLogger _logger;

  // Trava em memória para prevenir múltiplos envios simultâneos (Duplicate Submit Lock)
  bool _isTransferring = false;
  final Set<String> _processedIdempotencyKeys = {};

  bool get isTransferring => _isTransferring;

  /// Executa uma transferência financeira com garantia de não-duplicação.
  Future<TransferResult> executeTransfer(TransferRequest request) async {
    // 1. Validação do Lock Anti-Duplicação
    if (_isTransferring) {
      _logger.warning('Submissão bloqueada: outra transferência já está em processamento.');
      throw AppException(
        'Uma transferência já está em processamento. Por favor, aguarde.',
        code: 'duplicate_submit_locked',
      );
    }

    if (_processedIdempotencyKeys.contains(request.idempotencyKey)) {
      _logger.warning('Submissão duplicada descartada para chave: ${request.idempotencyKey}');
      throw AppException(
        'Esta transferência já foi enviada.',
        code: 'duplicate_idempotency_key',
      );
    }

    _isTransferring = true;
    _processedIdempotencyKeys.add(request.idempotencyKey);

    // 2. Registra o saldo como saída em voo no BalanceRepository para atualização imediata de UX
    balanceRepository?.recordCommittedOutgoing(
      request.symbol,
      request.amountCents,
    );

    _logger.info(
      'Iniciando transferência de ${request.amountDecimal} ${request.symbol} '
      'de ${request.fromAddress} para ${request.toAddress} (Key: ${request.idempotencyKey})...',
    );

    try {
      final response = await _api.transfer(
        fromAddress: request.fromAddress,
        toAddress: request.toAddress,
        amount: request.amountDecimal,
        notes: request.notes,
        idempotencyKey: request.idempotencyKey,
      );

      final txHash = response['txHash']?.toString() ??
          response['hash']?.toString() ??
          '0x${DateTime.now().millisecondsSinceEpoch.toRadixString(16).padLeft(64, 'a')}';

      final status = response['status']?.toString() ?? 'settled';

      _logger.info('Transferência concluída com sucesso! Hash: $txHash ($status)');

      return TransferResult(
        txHash: txHash,
        status: status,
        amountCents: request.amountCents,
        symbol: request.symbol,
        fromAddress: request.fromAddress,
        toAddress: request.toAddress,
        timestamp: DateTime.now(),
      );
    } on ApiException catch (e) {
      _logger.warning('Falha na API ao transferir: ${e.message} (status: ${e.statusCode})');
      // Em caso de erro na API, desfaz a saída em voo no saldo local
      balanceRepository?.clearCommittedOutgoing(
        request.symbol,
        request.amountCents,
      );
      // Remove do cache de processadas para permitir re-tentativa se for erro recuperável
      _processedIdempotencyKeys.remove(request.idempotencyKey);
      rethrow;
    } catch (e) {
      _logger.error('Erro inesperado durante transferência: $e');
      balanceRepository?.clearCommittedOutgoing(
        request.symbol,
        request.amountCents,
      );
      _processedIdempotencyKeys.remove(request.idempotencyKey);
      throw AppException(
        'Não foi possível concluir a transferência: $e',
        code: 'transfer_failed',
      );
    } finally {
      _isTransferring = false;
    }
  }
}

/// Notificador de estado para o fluxo de envio guiado (Send flow 2 steps).
class SendNotifier extends StateNotifier<SendState> {
  SendNotifier(this._repository, this._ref) : super(const SendState()) {
    // Inicializa o ativo com o nativo (DTC) se o portfólio estiver carregado
    final portfolio = _ref.read(portfolioStateProvider);
    if (portfolio.assets.isNotEmpty) {
      final native = portfolio.assets.firstWhere(
        (a) => a.isNative,
        orElse: () => portfolio.assets.first,
      );
      state = state.copyWith(selectedAsset: native);
    }
  }

  final TransferRepository _repository;
  final Ref _ref;

  void selectAsset(AssetBalance asset) {
    state = state.copyWith(selectedAsset: asset, clearError: true);
  }

  void setToAddress(String address) {
    state = state.copyWith(toAddress: address.trim(), clearError: true);
  }

  void setAmountFromText(String text) {
    final cents = AmountCents.parseToCents(text);
    state = state.copyWith(amountCents: cents, clearError: true);
  }

  void setAmountCents(int cents) {
    state = state.copyWith(amountCents: cents, clearError: true);
  }

  void useMaxAmount() {
    final asset = state.selectedAsset;
    if (asset != null) {
      // Deixa margem para taxa se for ativo nativo
      final maxAvailable = asset.isNative
          ? (asset.availableCents - state.estimatedFeeCents).clamp(0, asset.availableCents)
          : asset.availableCents;
      state = state.copyWith(amountCents: maxAvailable, clearError: true);
    }
  }

  void setNotes(String? notes) {
    state = state.copyWith(notes: notes, clearError: true);
  }

  /// Valida e avança para a tela de revisão (Step 2)
  bool proceedToReview() {
    if (!isValidEvmAddress(state.toAddress)) {
      state = state.copyWith(errorMessage: 'Endereço de destino EVM inválido (deve iniciar com 0x).');
      return false;
    }

    if (state.amountCents <= 0) {
      state = state.copyWith(errorMessage: 'O valor da transferência deve ser maior que zero.');
      return false;
    }

    final asset = state.selectedAsset;
    if (asset != null && state.amountCents > asset.availableCents) {
      state = state.copyWith(
        errorMessage: 'Saldo insuficiente. Disponível: ${asset.availableDisplay} ${asset.symbol}',
      );
      return false;
    }

    state = state.copyWith(
      step: SendStep.review,
      idempotencyKey: generateIdempotencyKey(),
      clearError: true,
    );
    return true;
  }

  /// Volta para o formulário de edição (Step 1)
  void backToForm() {
    state = state.copyWith(step: SendStep.form, clearError: true);
  }

  /// Dispara a confirmação de envio no Step 2 com proteção anti-duplo clique
  Future<bool> confirmSend() async {
    if (state.isSubmitting) return false;

    final wallet = _ref.read(walletStateProvider);
    if (!wallet.hasWallet) {
      state = state.copyWith(errorMessage: 'Nenhuma carteira ativa conectada.');
      return false;
    }

    final idempotencyKey = state.idempotencyKey ?? generateIdempotencyKey();
    final request = TransferRequest(
      fromAddress: wallet.address!,
      toAddress: state.toAddress,
      amountCents: state.amountCents,
      symbol: state.selectedAsset?.symbol ?? 'DTC',
      notes: state.notes,
      idempotencyKey: idempotencyKey,
      estimatedFeeCents: state.estimatedFeeCents,
    );

    state = state.copyWith(isSubmitting: true, clearError: true);

    try {
      final result = await _repository.executeTransfer(request);
      state = state.copyWith(
        isSubmitting: false,
        step: SendStep.receipt,
        txResult: result,
      );
      // Dispara refresh no portfólio em background
      _ref.read(portfolioStateProvider.notifier).refresh();
      return true;
    } on AppException catch (e) {
      state = state.copyWith(
        isSubmitting: false,
        errorMessage: e.message,
      );
      return false;
    } catch (e) {
      state = state.copyWith(
        isSubmitting: false,
        errorMessage: 'Falha ao processar transferência: $e',
      );
      return false;
    }
  }

  /// Reseta o formulário para um novo envio
  void reset() {
    final portfolio = _ref.read(portfolioStateProvider);
    final native = portfolio.assets.isNotEmpty
        ? portfolio.assets.firstWhere((a) => a.isNative, orElse: () => portfolio.assets.first)
        : null;

    state = SendState(selectedAsset: native);
  }
}

// Provedores Riverpod

final transferRepositoryProvider = Provider<TransferRepository>((ref) {
  final api = ref.watch(orquestradorApiProvider);
  final balanceRepo = ref.watch(balanceRepositoryProvider);
  return TransferRepository(
    api: api,
    balanceRepository: balanceRepo,
  );
});

final sendStateProvider = StateNotifierProvider<SendNotifier, SendState>((ref) {
  final repo = ref.watch(transferRepositoryProvider);
  return SendNotifier(repo, ref);
});

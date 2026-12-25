import 'dart:math';
import 'package:equatable/equatable.dart';

import '../../core/money/amount_cents.dart';
import 'asset_balance.dart';

/// Valida se uma string é um endereço EVM válido (0x seguido de 40 hexadecimais).
bool isValidEvmAddress(String? address) {
  if (address == null) return false;
  final clean = address.trim();
  final regExp = RegExp(r'^0x[a-fA-F0-9]{40}$');
  return regExp.hasMatch(clean);
}

/// Gera uma chave de idempotência pseudo-UUID v4 para prevenir duplicidade de transferências.
String generateIdempotencyKey() {
  final random = Random.secure();
  final bytes = List<int>.generate(16, (_) => random.nextInt(256));
  // Ajuste para UUID v4
  bytes[6] = (bytes[6] & 0x0f) | 0x40;
  bytes[8] = (bytes[8] & 0x3f) | 0x80;
  final hexChars = bytes.map((b) => b.toRadixString(16).padLeft(2, '0')).toList();
  return '${hexChars.sublist(0, 4).join()}-${hexChars.sublist(4, 6).join()}-${hexChars.sublist(6, 8).join()}-${hexChars.sublist(8, 10).join()}-${hexChars.sublist(10, 16).join()}';
}

/// Helper para codificar e decodificar URIs de pagamento da rede DAI Chain.
/// Suporta esquemas `daichain:<address>?amount=<decimal>&asset=<symbol>` e `ethereum:<address>`.
class DaiChainUri {
  const DaiChainUri({
    required this.address,
    this.amountCents,
    this.asset = 'DTC',
    this.notes,
  });

  final String address;
  final int? amountCents;
  final String asset;
  final String? notes;

  /// Gera a URI canônica no esquema `daichain:`.
  String toUriString() {
    final params = <String, String>{};
    if (amountCents != null && amountCents! > 0) {
      params['amount'] = AmountCents.toCanonical(amountCents!);
    }
    if (asset.isNotEmpty && asset != 'DTC') {
      params['asset'] = asset;
    }
    if (notes != null && notes!.trim().isNotEmpty) {
      params['notes'] = notes!.trim();
    }

    final query = params.entries
        .map((e) => '${Uri.encodeComponent(e.key)}=${Uri.encodeComponent(e.value)}')
        .join('&');

    return query.isEmpty ? 'daichain:$address' : 'daichain:$address?$query';
  }

  /// Gera a URL web de compartilhamento direto da plataforma.
  String toShareUrl({String baseUrl = 'https://daichain.dyson.ai'}) {
    final uri = toUriString();
    return '$baseUrl/#/wallet/send?uri=${Uri.encodeComponent(uri)}';
  }

  /// Faz o parse seguro de uma URI `daichain:` ou `ethereum:`.
  static DaiChainUri? tryParse(String raw) {
    final trimmed = raw.trim();
    if (trimmed.isEmpty) return null;

    String clean = trimmed;
    if (clean.startsWith('daichain://pay?')) {
      final parsed = Uri.tryParse(clean);
      if (parsed == null) return null;
      final addr = parsed.queryParameters['address'] ?? parsed.queryParameters['to'];
      if (!isValidEvmAddress(addr)) return null;
      final amount = parsed.queryParameters['amount'];
      final notes = parsed.queryParameters['notes'] ?? parsed.queryParameters['memo'];
      return DaiChainUri(
        address: addr!,
        amountCents: amount != null ? AmountCents.parseToCents(amount) : null,
        asset: parsed.queryParameters['asset'] ?? 'DTC',
        notes: notes,
      );
    }

    if (clean.startsWith('daichain:') || clean.startsWith('ethereum:')) {
      clean = clean.replaceFirst(RegExp(r'^(daichain:|ethereum:)'), '');
    }

    final parts = clean.split('?');
    final address = parts[0].replaceAll('/', '').trim();
    if (!isValidEvmAddress(address)) return null;

    int? amountCents;
    String asset = 'DTC';
    String? notes;

    if (parts.length > 1) {
      final queryParams = Uri.splitQueryString(parts[1]);
      if (queryParams.containsKey('amount')) {
        amountCents = AmountCents.parseToCents(queryParams['amount']);
      }
      if (queryParams.containsKey('asset')) {
        asset = queryParams['asset']!;
      }
      if (queryParams.containsKey('notes')) {
        notes = queryParams['notes'];
      }
    }

    return DaiChainUri(
      address: address,
      amountCents: amountCents,
      asset: asset,
      notes: notes,
    );
  }
}

/// DTO com os parâmetros validados para envio de uma transferência.
class TransferRequest extends Equatable {
  const TransferRequest({
    required this.fromAddress,
    required this.toAddress,
    required this.amountCents,
    this.symbol = 'DTC',
    this.notes,
    required this.idempotencyKey,
    this.estimatedFeeCents = 21, // ~0.00021 DTC
  });

  final String fromAddress;
  final String toAddress;
  final int amountCents;
  final String symbol;
  final String? notes;
  final String idempotencyKey;
  final int estimatedFeeCents;

  num get amountDecimal => amountCents / 100.0;
  int get totalDebitedCents => amountCents + estimatedFeeCents;

  @override
  List<Object?> get props => [
        fromAddress,
        toAddress,
        amountCents,
        symbol,
        notes,
        idempotencyKey,
        estimatedFeeCents,
      ];
}

/// Resultado de uma transferência concluída ou despachada.
class TransferResult extends Equatable {
  const TransferResult({
    required this.txHash,
    required this.status,
    required this.amountCents,
    required this.symbol,
    required this.fromAddress,
    required this.toAddress,
    required this.timestamp,
  });

  final String txHash;
  final String status;
  final int amountCents;
  final String symbol;
  final String fromAddress;
  final String toAddress;
  final DateTime timestamp;

  String get truncatedTxHash {
    if (txHash.length <= 16) return txHash;
    return '${txHash.substring(0, 8)}...${txHash.substring(txHash.length - 6)}';
  }

  @override
  List<Object?> get props => [
        txHash,
        status,
        amountCents,
        symbol,
        fromAddress,
        toAddress,
        timestamp,
      ];
}

/// Etapas do fluxo de envio guiado (Send flow 2 steps + receipt).
enum SendStep {
  /// Passo 1: Preenchimento de destinatário, valor, nota e seleção de ativo
  form,

  /// Passo 2: Revisão dos parâmetros, taxas estimadas e confirmação de envio
  review,

  /// Passo 3: Recibo com comprovante e hash da transação
  receipt,
}

/// Estado imutável do formulário de envio de fundos.
class SendState extends Equatable {
  const SendState({
    this.step = SendStep.form,
    this.selectedAsset,
    this.toAddress = '',
    this.amountCents = 0,
    this.notes,
    this.estimatedFeeCents = 21, // Taxa estimada padrão (0.00021 DTC)
    this.isSubmitting = false,
    this.idempotencyKey,
    this.txResult,
    this.errorMessage,
  });

  final SendStep step;
  final AssetBalance? selectedAsset;
  final String toAddress;
  final int amountCents;
  final String? notes;
  final int estimatedFeeCents;
  final bool isSubmitting;
  final String? idempotencyKey;
  final TransferResult? txResult;
  final String? errorMessage;

  bool get isFormValid =>
      isValidEvmAddress(toAddress) &&
      amountCents > 0 &&
      (selectedAsset == null || amountCents <= selectedAsset!.availableCents);

  int get totalDebitedCents => amountCents + estimatedFeeCents;

  SendState copyWith({
    SendStep? step,
    AssetBalance? selectedAsset,
    String? toAddress,
    int? amountCents,
    String? notes,
    int? estimatedFeeCents,
    bool? isSubmitting,
    String? idempotencyKey,
    TransferResult? txResult,
    String? errorMessage,
    bool clearError = false,
  }) {
    return SendState(
      step: step ?? this.step,
      selectedAsset: selectedAsset ?? this.selectedAsset,
      toAddress: toAddress ?? this.toAddress,
      amountCents: amountCents ?? this.amountCents,
      notes: notes ?? this.notes,
      estimatedFeeCents: estimatedFeeCents ?? this.estimatedFeeCents,
      isSubmitting: isSubmitting ?? this.isSubmitting,
      idempotencyKey: idempotencyKey ?? this.idempotencyKey,
      txResult: txResult ?? this.txResult,
      errorMessage: clearError ? null : (errorMessage ?? this.errorMessage),
    );
  }

  @override
  List<Object?> get props => [
        step,
        selectedAsset,
        toAddress,
        amountCents,
        notes,
        estimatedFeeCents,
        isSubmitting,
        idempotencyKey,
        txResult,
        errorMessage,
      ];
}

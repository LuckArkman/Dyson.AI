import 'package:flutter/material.dart';
import '../../ui/theme/daichain_theme.dart';

/// Status do ciclo de vida de uma transação na rede DAI Chain (Sprint 15 • W08/W09).
enum TransactionStatus {
  /// Transação liquidada e incluída em bloco confirmado na cadeia
  settled,

  /// Transação submetida em propagação no pool de transações
  processing,

  /// Transação aceita localmente pelo cliente
  localAccepted,

  /// Transação enfileirada para sincronização
  queuedForSync,

  /// Transação rejeitada pelo nó ou regras de consenso
  rejected,

  /// Transação que expirou no mempool sem mineração
  expired,

  /// Transação cancelada pelo usuário ou autoridade
  canceled,

  /// Rascunho inicial
  draft,
}

/// Extensão com lógica de negócios, cores e labels em português para TransactionStatus.
extension TransactionStatusX on TransactionStatus {
  String get wireName => name;

  /// Retorna o rótulo legível padronizado em pt-BR.
  String get label => switch (this) {
        TransactionStatus.settled => 'Liquidada',
        TransactionStatus.processing => 'Em processamento',
        TransactionStatus.localAccepted => 'Aceita localmente',
        TransactionStatus.queuedForSync => 'Aguardando sync',
        TransactionStatus.rejected => 'Rejeitada',
        TransactionStatus.expired => 'Expirada',
        TransactionStatus.canceled => 'Cancelada',
        TransactionStatus.draft => 'Rascunho',
      };

  /// Cor temática do status para uso no StatusChip.
  Color get color => switch (this) {
        TransactionStatus.settled => DaiChainColors.success,
        TransactionStatus.processing => DaiChainColors.warning,
        TransactionStatus.localAccepted => DaiChainColors.goldSoft,
        TransactionStatus.queuedForSync => DaiChainColors.mist,
        TransactionStatus.rejected => DaiChainColors.danger,
        TransactionStatus.expired => DaiChainColors.mist,
        TransactionStatus.canceled => DaiChainColors.mist,
        TransactionStatus.draft => DaiChainColors.mist,
      };

  /// Ícone representativo do status.
  IconData get icon => switch (this) {
        TransactionStatus.settled => Icons.check_circle_rounded,
        TransactionStatus.processing => Icons.sync_rounded,
        TransactionStatus.localAccepted => Icons.schedule_rounded,
        TransactionStatus.queuedForSync => Icons.cloud_upload_outlined,
        TransactionStatus.rejected => Icons.cancel_rounded,
        TransactionStatus.expired => Icons.timer_off_outlined,
        TransactionStatus.canceled => Icons.block_rounded,
        TransactionStatus.draft => Icons.edit_note_rounded,
      };

  /// Indica se a transação atingiu um estado terminal irreversível.
  bool get isTerminal =>
      this == TransactionStatus.settled ||
      this == TransactionStatus.rejected ||
      this == TransactionStatus.expired ||
      this == TransactionStatus.canceled;

  /// Faz o parse tolerante a maiúsculas, minúsculas e variações usuais da API.
  static TransactionStatus parse(dynamic raw) {
    if (raw == null) return TransactionStatus.draft;
    final s = raw.toString().trim().toLowerCase();

    return switch (s) {
      'settled' || 'confirmed' || 'success' || 'completed' => TransactionStatus.settled,
      'processing' || 'pending' || 'in_flight' || 'mining' => TransactionStatus.processing,
      'localaccepted' || 'local_accepted' => TransactionStatus.localAccepted,
      'queuedforsync' || 'queued' => TransactionStatus.queuedForSync,
      'rejected' || 'failed' || 'error' => TransactionStatus.rejected,
      'expired' => TransactionStatus.expired,
      'canceled' || 'cancelled' => TransactionStatus.canceled,
      _ => TransactionStatus.settled, // Por padrão, transações retornadas pelo Mongo já são liquidadas
    };
  }
}

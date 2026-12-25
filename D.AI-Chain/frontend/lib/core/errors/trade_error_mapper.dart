import 'dart:async';
import 'dart:io';

import 'package:equatable/equatable.dart';
import 'package:flutter/material.dart';
import 'package:google_fonts/google_fonts.dart';

import '../../domain/trade/trade_models.dart';
import '../../ui/theme/daichain_theme.dart';
import 'app_exception.dart';

/// Códigos padronizados de erros de negociação (Sprint 25 • T07+).
enum TradeErrorCode {
  /// Cotação/prévia expirada (timeout de 45s ou aviso do backend).
  quoteExpired,

  /// Saldo insuficiente de DTC (venda) ou USD (compra).
  insufficientBalance,

  /// Rejeição deliberada ou cancelamento pelo usuário.
  userRejected,

  /// Preço variou além da margem estimada de tolerância (slippage).
  slippageExceeded,

  /// Livro de ofertas sem liquidez suficiente para atender ao volume.
  insufficientLiquidity,

  /// Montante inválido (menor ou igual a zero, nulo ou formato incorreto).
  invalidAmount,

  /// Sessão de autenticação expirada ou token JWT ausente/inválido (HTTP 401).
  unauthorized,

  /// Acesso negado ou restrição na carteira (HTTP 403).
  forbidden,

  /// Tempo limite de conexão com o nó ou serviço esgotado (HTTP 408 / Timeout).
  networkTimeout,

  /// Falha ao conectar ao nó da DAI Chain ou Orquestrador (:5001 offline).
  connectionError,

  /// Excesso de requisições em curto intervalo (HTTP 429).
  rateLimit,

  /// Nó sincronizando blocos; transações temporariamente bloqueadas.
  nodeSyncing,

  /// Erro interno no servidor do Orquestrador (HTTP 500+).
  serverError,

  /// Erro genérico não catalogado com fallback seguro.
  unknown,
}

/// Nível de severidade visual da exceção de negociação (Sprint 25 • T07+).
enum TradeErrorSeverity {
  /// Informativo / neutro: cancelamentos, reversões pacíficas.
  info,

  /// Aviso de negócio: cotação expirada, saldo insuficiente, slippage.
  warning,

  /// Falha técnica / crítica: queda de rede, nó indisponível, 500.
  error,
}

/// Entidade rica com informações de exceção e instruções de UX para negociação.
class TradeErrorInfo extends Equatable {
  const TradeErrorInfo({
    required this.code,
    required this.codeString,
    required this.title,
    required this.userMessage,
    required this.suggestedAction,
    this.retryActionLabel,
    required this.severity,
    required this.isRetryable,
    this.isCancellation = false,
    this.httpStatus,
    this.originalError,
  });

  final TradeErrorCode code;
  final String codeString;
  final String title;
  final String userMessage;
  final String suggestedAction;
  final String? retryActionLabel;
  final TradeErrorSeverity severity;
  final bool isRetryable;
  final bool isCancellation;
  final int? httpStatus;
  final dynamic originalError;

  bool get isWarning => severity == TradeErrorSeverity.warning;
  bool get isError => severity == TradeErrorSeverity.error;
  bool get isInfo => severity == TradeErrorSeverity.info;

  @override
  List<Object?> get props => [
        code,
        codeString,
        title,
        userMessage,
        suggestedAction,
        retryActionLabel,
        severity,
        isRetryable,
        isCancellation,
        httpStatus,
        originalError?.toString(),
      ];
}

/// Mapeador canônico de exceções e respostas de erro da API de negociação (Sprint 25 • T07+).
/// Transforma exceções de rede, códigos de status e mensagens em instruções claras de UX.
class TradeErrorMapper {
  static const Map<TradeErrorCode, TradeErrorInfo> _catalog = {
    TradeErrorCode.quoteExpired: TradeErrorInfo(
      code: TradeErrorCode.quoteExpired,
      codeString: 'quote_expired',
      title: 'Cotação Expirada',
      userMessage:
          'O tempo limite da prévia de preço expirou para proteger sua ordem contra variações de mercado.',
      suggestedAction:
          'Atualize a cotação com o preço de mercado mais recente para continuar.',
      retryActionLabel: 'Atualizar Cotação',
      severity: TradeErrorSeverity.warning,
      isRetryable: true,
      httpStatus: 408,
    ),
    TradeErrorCode.insufficientBalance: TradeErrorInfo(
      code: TradeErrorCode.insufficientBalance,
      codeString: 'insufficient_balance',
      title: 'Saldo Insuficiente',
      userMessage:
          'Você não possui saldo disponível suficiente para liquidar esta operação no momento.',
      suggestedAction:
          'Reduza a quantidade negociada ou adicione fundos à sua carteira antes de tentar novamente.',
      retryActionLabel: 'Ajustar Quantidade',
      severity: TradeErrorSeverity.warning,
      isRetryable: true,
      httpStatus: 400,
    ),
    TradeErrorCode.userRejected: TradeErrorInfo(
      code: TradeErrorCode.userRejected,
      codeString: 'user_rejected',
      title: 'Operação Cancelada',
      userMessage: 'A ordem de negociação foi cancelada pelo usuário.',
      suggestedAction: 'Você pode iniciar uma nova negociação quando desejar.',
      retryActionLabel: null,
      severity: TradeErrorSeverity.info,
      isRetryable: false,
      isCancellation: true,
    ),
    TradeErrorCode.slippageExceeded: TradeErrorInfo(
      code: TradeErrorCode.slippageExceeded,
      codeString: 'slippage_exceeded',
      title: 'Variação de Preço (Slippage)',
      userMessage:
          'O preço de mercado variou além da margem de tolerância estimada durante a execução.',
      suggestedAction:
          'Revise a cotação atual e tente executar novamente com a nova precificação.',
      retryActionLabel: 'Recalcular e Tentar',
      severity: TradeErrorSeverity.warning,
      isRetryable: true,
      httpStatus: 422,
    ),
    TradeErrorCode.insufficientLiquidity: TradeErrorInfo(
      code: TradeErrorCode.insufficientLiquidity,
      codeString: 'insufficient_liquidity',
      title: 'Liquidez Insuficiente no Nó',
      userMessage:
          'Não há ofertas suficientes no livro de ordens para liquidar o montante solicitado.',
      suggestedAction:
          'Tente negociar um montante menor ou aguarde a reposição de liquidez pelos formadores de mercado.',
      retryActionLabel: 'Tentar com Menor Valor',
      severity: TradeErrorSeverity.warning,
      isRetryable: true,
      httpStatus: 400,
    ),
    TradeErrorCode.invalidAmount: TradeErrorInfo(
      code: TradeErrorCode.invalidAmount,
      codeString: 'invalid_amount',
      title: 'Quantidade Inválida',
      userMessage:
          'A quantidade informada é inválida ou inferior ao limite mínimo permitido.',
      suggestedAction:
          'Digite um valor positivo válido para prosseguir com a ordem.',
      retryActionLabel: 'Corrigir Quantidade',
      severity: TradeErrorSeverity.warning,
      isRetryable: true,
      httpStatus: 400,
    ),
    TradeErrorCode.unauthorized: TradeErrorInfo(
      code: TradeErrorCode.unauthorized,
      codeString: 'unauthorized',
      title: 'Sessão Não Autorizada',
      userMessage:
          'Sua sessão de acesso expirou ou o token JWT não possui permissão para executar negociações.',
      suggestedAction:
          'Faça login novamente na sua conta para reestabelecer as permissões de negociação.',
      retryActionLabel: 'Fazer Login',
      severity: TradeErrorSeverity.error,
      isRetryable: true,
      httpStatus: 401,
    ),
    TradeErrorCode.forbidden: TradeErrorInfo(
      code: TradeErrorCode.forbidden,
      codeString: 'forbidden',
      title: 'Acesso Negado',
      userMessage:
          'Sua carteira ou perfil não possui autorização para operar neste par de negociação.',
      suggestedAction:
          'Verifique as permissões de sua carteira ou contate os administradores da rede.',
      retryActionLabel: 'Verificar Permissões',
      severity: TradeErrorSeverity.error,
      isRetryable: false,
      httpStatus: 403,
    ),
    TradeErrorCode.rateLimit: TradeErrorInfo(
      code: TradeErrorCode.rateLimit,
      codeString: 'rate_limit',
      title: 'Muitas Requisições',
      userMessage:
          'Detectamos muitas ordens consecutivas em curto intervalo de tempo.',
      suggestedAction:
          'Aguarde alguns segundos antes de submeter uma nova negociação.',
      retryActionLabel: 'Aguardar e Tentar',
      severity: TradeErrorSeverity.warning,
      isRetryable: true,
      httpStatus: 429,
    ),
    TradeErrorCode.networkTimeout: TradeErrorInfo(
      code: TradeErrorCode.networkTimeout,
      codeString: 'timeout',
      title: 'Tempo Limite Esgotado',
      userMessage:
          'O nó de negociação demorou mais que o esperado para responder à solicitação.',
      suggestedAction:
          'Verifique sua conexão e consulte seu histórico para confirmar se a transação foi enviada.',
      retryActionLabel: 'Tentar Novamente',
      severity: TradeErrorSeverity.error,
      isRetryable: true,
      httpStatus: 408,
    ),
    TradeErrorCode.connectionError: TradeErrorInfo(
      code: TradeErrorCode.connectionError,
      codeString: 'connection_error',
      title: 'Falha de Conexão com o Nó',
      userMessage:
          'Não foi possível estabelecer contato com a API do Orquestrador da DAI Chain (:5001).',
      suggestedAction:
          'Verifique se o nó local está em execução e se sua conexão com a rede está ativa.',
      retryActionLabel: 'Reconectar',
      severity: TradeErrorSeverity.error,
      isRetryable: true,
    ),
    TradeErrorCode.nodeSyncing: TradeErrorInfo(
      code: TradeErrorCode.nodeSyncing,
      codeString: 'node_syncing',
      title: 'Nó em Sincronização',
      userMessage:
          'O nó da DAI Chain está sincronizando novos blocos e não pode processar ordens no momento.',
      suggestedAction:
          'Aguarde a conclusão da sincronização do bloco atual e tente novamente.',
      retryActionLabel: 'Verificar Status',
      severity: TradeErrorSeverity.warning,
      isRetryable: true,
      httpStatus: 503,
    ),
    TradeErrorCode.serverError: TradeErrorInfo(
      code: TradeErrorCode.serverError,
      codeString: 'server_error',
      title: 'Instabilidade no Servidor',
      userMessage:
          'Ocorreu uma falha interna nos serviços do Orquestrador ao processar sua ordem.',
      suggestedAction:
          'Tente novamente em instantes. Nenhuma taxa ou débito foi efetuado na sua conta.',
      retryActionLabel: 'Tentar Novamente',
      severity: TradeErrorSeverity.error,
      isRetryable: true,
      httpStatus: 500,
    ),
    TradeErrorCode.unknown: TradeErrorInfo(
      code: TradeErrorCode.unknown,
      codeString: 'unknown_error',
      title: 'Falha na Negociação',
      userMessage:
          'Não foi possível concluir a ordem devido a um erro inesperado no sistema.',
      suggestedAction:
          'Verifique os dados da sua ordem e tente novamente em instantes.',
      retryActionLabel: 'Tentar Novamente',
      severity: TradeErrorSeverity.error,
      isRetryable: true,
    ),
  };

  /// Mapeia qualquer erro, exceção ou código para uma instância de [TradeErrorInfo].
  ///
  /// Suporta:
  /// - Verificação preventiva de expiração via [preview]
  /// - Exceções do tipo [ApiException] e [AppException]
  /// - Exceções de rede ([SocketException], [TimeoutException])
  /// - Exceções de formato e argumento ([ArgumentError], [FormatException])
  /// - Strings brutas vindas da API ou mensagens em JSON
  static TradeErrorInfo resolve(dynamic error, {TradePreview? preview}) {
    // 1. Verificação de expiração da prévia (prioritária)
    if (preview != null && preview.isExpired) {
      return _catalog[TradeErrorCode.quoteExpired]!;
    }

    // 2. Se já for um TradeErrorInfo, preserva
    if (error is TradeErrorInfo) {
      return error;
    }

    // 3. Exceções de Timeout
    if (error is TimeoutException || error is NetworkTimeoutException) {
      return _catalog[TradeErrorCode.networkTimeout]!;
    }

    // 4. Exceções de Conexão / Rede do sistema
    if (error is SocketException) {
      return _catalog[TradeErrorCode.connectionError]!;
    }

    // 5. Exceções de Argumento / Formato
    if (error is ArgumentError) {
      return _catalog[TradeErrorCode.invalidAmount]!;
    }

    // 6. Tratamento de ApiException e códigos HTTP
    if (error is ApiException) {
      final status = error.statusCode;
      if (status == 401) return _catalog[TradeErrorCode.unauthorized]!;
      if (status == 403) return _catalog[TradeErrorCode.forbidden]!;
      if (status == 408) return _catalog[TradeErrorCode.networkTimeout]!;
      if (status == 429) return _catalog[TradeErrorCode.rateLimit]!;
      if (status == 503) return _catalog[TradeErrorCode.nodeSyncing]!;
      if (status != null && status >= 500) return _catalog[TradeErrorCode.serverError]!;

      // Se tiver mensagem interna, analisa no passo 7
      return _resolveFromString(error.message, httpStatus: status, originalError: error);
    }

    // 7. Análise de texto de erro / mensagens de exceções genéricas
    final rawString = error?.toString() ?? '';
    return _resolveFromString(rawString, originalError: error);
  }

  /// Retorna a representação de cancelamento amigável / não alarmista.
  static TradeErrorInfo resolveUserCancellation({String? customMessage}) {
    final base = _catalog[TradeErrorCode.userRejected]!;
    if (customMessage == null) return base;

    return TradeErrorInfo(
      code: base.code,
      codeString: base.codeString,
      title: base.title,
      userMessage: customMessage,
      suggestedAction: base.suggestedAction,
      retryActionLabel: null,
      severity: base.severity,
      isRetryable: false,
      isCancellation: true,
    );
  }

  /// Busca no catálogo por chave ou mensagem.
  static TradeErrorInfo _resolveFromString(
    String raw, {
    int? httpStatus,
    dynamic originalError,
  }) {
    final text = raw.toLowerCase().trim();

    // Verificações por termos específicos

    // A) Cancelamento / Rejeição voluntária
    if (_containsAny(text, [
      'cancel',
      'rejeit',
      'user rejected',
      'user cancel',
      'aborted',
      'denied',
      'operacao cancelada',
      'ordem cancelada',
    ])) {
      return _catalog[TradeErrorCode.userRejected]!;
    }

    // B) Cotação expirada / stale quote
    if (_containsAny(text, [
      'expirad',
      'expired',
      'quote expired',
      'stale quote',
      'price expired',
      'previa expirou',
    ])) {
      return _catalog[TradeErrorCode.quoteExpired]!;
    }

    // C) Saldo insuficiente
    if (_containsAny(text, [
      'saldo insuficiente',
      'insufficient balance',
      'insufficient funds',
      'not enough balance',
      'saldo menor',
      'saldo insuficiente de dtc',
    ])) {
      return _catalog[TradeErrorCode.insufficientBalance]!;
    }

    // D) Slippage / Variação de preço
    if (_containsAny(text, [
      'slippage',
      'deslizamento',
      'price moved',
      'price tolerance',
      'variacao de preco',
    ])) {
      return _catalog[TradeErrorCode.slippageExceeded]!;
    }

    // E) Liquidez insuficiente
    if (_containsAny(text, [
      'liquidez',
      'liquidity',
      'livro vazio',
      'orderbook empty',
      'sem ofertas',
    ])) {
      return _catalog[TradeErrorCode.insufficientLiquidity]!;
    }

    // F) Quantidade inválida
    if (_containsAny(text, [
      'quantidade invalida',
      'invalid amount',
      'amount <= 0',
      'valor invalido',
      'montante invalido',
    ])) {
      return _catalog[TradeErrorCode.invalidAmount]!;
    }

    // G) Autenticação / JWT
    if (_containsAny(text, [
      'unauthorized',
      'nao autorizado',
      'jwt',
      'token expirado',
      'token expired',
      'login necessario',
    ])) {
      return _catalog[TradeErrorCode.unauthorized]!;
    }

    // H) Conexão / Rede / Host
    if (_containsAny(text, [
      'connection refused',
      'failed to fetch',
      'network error',
      'conexao recusada',
      'sem conexao',
      'socketexception',
    ])) {
      return _catalog[TradeErrorCode.connectionError]!;
    }

    // I) Timeout
    if (_containsAny(text, [
      'timeout',
      'tempo limite',
      'timed out',
      'deadline exceeded',
    ])) {
      return _catalog[TradeErrorCode.networkTimeout]!;
    }

    // J) Nó sincronizando
    if (_containsAny(text, [
      'syncing',
      'sincronizando',
      'mempool cheio',
    ])) {
      return _catalog[TradeErrorCode.nodeSyncing]!;
    }

    // K) Erro de servidor
    if (_containsAny(text, [
      'internal server error',
      'erro interno',
      'server error',
      '500',
    ])) {
      return _catalog[TradeErrorCode.serverError]!;
    }

    // Fallback amigável
    return TradeErrorInfo(
      code: TradeErrorCode.unknown,
      codeString: 'unknown_error',
      title: 'Falha na Negociação',
      userMessage: raw.isNotEmpty && !raw.contains('Instance of')
          ? raw
          : 'Não foi possível concluir a ordem devido a um erro inesperado.',
      suggestedAction:
          'Verifique os dados da sua ordem e tente novamente em instantes.',
      retryActionLabel: 'Tentar Novamente',
      severity: TradeErrorSeverity.error,
      isRetryable: true,
      httpStatus: httpStatus,
      originalError: originalError,
    );
  }

  static bool _containsAny(String text, List<String> patterns) {
    for (final p in patterns) {
      if (text.contains(p)) return true;
    }
    return false;
  }

  /// Retorna todo o catálogo de erros para testes e documentação.
  static Map<TradeErrorCode, TradeErrorInfo> get catalog =>
      Map.unmodifiable(_catalog);
}

/// Utilitários de feedback visual (Toasts não alarmistas e Snackbars) (Sprint 25 • AC 8).
class TradeErrorFeedback {
  /// Exibe um toast / snackbar calmo e não-alarmista para cancelamentos deliberados.
  static void showCancellationToast(
    BuildContext context, {
    String message = 'Negociação cancelada pelo usuário.',
  }) {
    ScaffoldMessenger.of(context).removeCurrentSnackBar();
    ScaffoldMessenger.of(context).showSnackBar(
      SnackBar(
        key: const Key('trade_cancellation_toast'),
        backgroundColor: DaiChainColors.slate,
        duration: const Duration(seconds: 3),
        behavior: SnackBarBehavior.floating,
        shape: RoundedRectangleBorder(
          borderRadius: BorderRadius.circular(10),
          side: BorderSide(color: Colors.white.withValues(alpha: 0.12)),
        ),
        content: Row(
          children: [
            const Icon(
              Icons.info_outline_rounded,
              color: DaiChainColors.mist,
              size: 20,
            ),
            const SizedBox(width: 12),
            Expanded(
              child: Text(
                message,
                style: GoogleFonts.outfit(
                  fontSize: 13,
                  color: Colors.white,
                  fontWeight: FontWeight.w500,
                ),
              ),
            ),
          ],
        ),
      ),
    );
  }

  /// Exibe um feedback informativo ou de aviso para exceções de negociação.
  static void showFeedback(
    BuildContext context,
    TradeErrorInfo error, {
    VoidCallback? onRetry,
  }) {
    if (error.isCancellation) {
      showCancellationToast(context, message: error.userMessage);
      return;
    }

    final color = error.isWarning
        ? Colors.orangeAccent
        : DaiChainColors.danger;

    final icon = error.isWarning
        ? Icons.warning_amber_rounded
        : Icons.error_outline_rounded;

    ScaffoldMessenger.of(context).removeCurrentSnackBar();
    ScaffoldMessenger.of(context).showSnackBar(
      SnackBar(
        key: Key('trade_error_toast_${error.codeString}'),
        backgroundColor: DaiChainColors.slateMid,
        duration: const Duration(seconds: 5),
        behavior: SnackBarBehavior.floating,
        shape: RoundedRectangleBorder(
          borderRadius: BorderRadius.circular(10),
          side: BorderSide(color: color.withValues(alpha: 0.4)),
        ),
        content: Row(
          children: [
            Icon(icon, color: color, size: 20),
            const SizedBox(width: 12),
            Expanded(
              child: Column(
                mainAxisSize: MainAxisSize.min,
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Text(
                    error.title,
                    style: GoogleFonts.spaceGrotesk(
                      fontSize: 13,
                      fontWeight: FontWeight.bold,
                      color: Colors.white,
                    ),
                  ),
                  Text(
                    error.userMessage,
                    style: GoogleFonts.outfit(
                      fontSize: 12,
                      color: DaiChainColors.mist,
                    ),
                  ),
                ],
              ),
            ),
          ],
        ),
        action: error.isRetryable && onRetry != null
            ? SnackBarAction(
                label: error.retryActionLabel ?? 'Tentar',
                textColor: DaiChainColors.gold,
                onPressed: onRetry,
              )
            : null,
      ),
    );
  }
}

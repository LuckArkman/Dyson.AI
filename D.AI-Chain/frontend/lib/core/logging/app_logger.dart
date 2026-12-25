import 'package:flutter/foundation.dart';

enum LogLevel { debug, info, warning, error }

/// Logger seguro com higienização estrita contra vazamento de segredos
/// (chaves privadas, sementes mnemônicas, senhas e tokens Bearer).
class AppLogger {
  AppLogger({
    this.name = 'DaiChain',
    this.logWriter,
  });

  final String name;
  final void Function(String message, LogLevel level)? logWriter;

  static final RegExp _privateKeyHexRegex = RegExp(
    r'\b(?:0x)?[0-9a-fA-F]{64}\b',
  );

  static final RegExp _jsonSecretKeyRegex = RegExp(
    r'("(?:privateKey|private_key|secret|seed|mnemonic|password|apiKey)":\s*")[^"]+(")',
    caseSensitive: false,
  );

  static final RegExp _bearerRegex = RegExp(
    r'(Bearer\s+)eyJ[a-zA-Z0-9_\-\.]+',
    caseSensitive: false,
  );

  /// Higieniza strings substituindo segredos por [REDACTED].
  static String sanitize(String input) {
    var sanitized = input;
    sanitized = sanitized.replaceAllMapped(_jsonSecretKeyRegex, (m) {
      return '${m.group(1)}[REDACTED]${m.group(2)}';
    });
    sanitized = sanitized.replaceAllMapped(_bearerRegex, (m) {
      return '${m.group(1)}[REDACTED_JWT]';
    });
    sanitized = sanitized.replaceAllMapped(_privateKeyHexRegex, (m) {
      return '[REDACTED_KEY_HEX]';
    });
    return sanitized;
  }

  void debug(String message) => log(message, LogLevel.debug);
  void info(String message) => log(message, LogLevel.info);
  void warning(String message) => log(message, LogLevel.warning);
  void error(String message, [Object? error, StackTrace? stackTrace]) {
    final buffer = StringBuffer(message);
    if (error != null) {
      buffer.write(' | Error: $error');
    }
    if (stackTrace != null) {
      buffer.write('\n$stackTrace');
    }
    log(buffer.toString(), LogLevel.error);
  }

  void log(String rawMessage, LogLevel level) {
    final sanitizedMessage = sanitize(rawMessage);
    final formatted = '[$name] [${level.name.toUpperCase()}] $sanitizedMessage';

    if (logWriter != null) {
      logWriter!(formatted, level);
      return;
    }

    if (kDebugMode) {
      debugPrint(formatted);
    }
  }
}

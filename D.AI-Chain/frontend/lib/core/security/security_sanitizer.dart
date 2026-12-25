/// Utilitário central de sanitização e higiene de segurança contra XSS e injeção de scripts (Sprint 34 • Hardening Web).
class SecuritySanitizer {
  SecuritySanitizer._();

  static final RegExp _htmlTagRegex = RegExp(r'<[^>]*>', multiLine: true, caseSensitive: false);
  static final RegExp _controlCharsRegex = RegExp(r'[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]');
  static final RegExp _scriptSignatureRegex = RegExp(
    r'(<script|javascript:|vbscript:|data:text/html|onload=|onerror=|onclick=|onmouseover=|eval\(|<iframe|<object|<embed)',
    caseSensitive: false,
  );
  static final RegExp _evmAddressRegex = RegExp(r'^0x[a-fA-F0-9]{40}$');

  /// Remove todas as tags HTML e delimitadores de markup de um texto.
  static String stripHtml(String? input) {
    if (input == null || input.isEmpty) return '';
    return input.replaceAll(_htmlTagRegex, '');
  }

  /// Higieniza texto de entrada de usuários ou respostas de API:
  /// remove tags HTML, neutraliza caracteres de controle invisíveis e aplica limite de tamanho.
  static String sanitizeText(String? input, {int? maxLength}) {
    if (input == null || input.isEmpty) return '';
    String sanitized = input.replaceAll(_controlCharsRegex, '');
    sanitized = sanitized.replaceAll(_htmlTagRegex, '');
    sanitized = sanitized.trim();
    if (maxLength != null && sanitized.length > maxLength) {
      sanitized = sanitized.substring(0, maxLength);
    }
    return sanitized;
  }

  /// Valida e higieniza URIs externas para prevenir esquemas perigosos (ex.: `javascript:alert(1)`).
  /// Apenas esquemas seguros (`http`, `https`, `ipfs`, `daichain`) são permitidos.
  static String sanitizeUri(String? uriString, {String fallback = ''}) {
    if (uriString == null || uriString.trim().isEmpty) return fallback;
    final trimmed = uriString.trim();

    // Bloqueia qualquer ocorrência de esquemas de injeção direta de scripts
    final lower = trimmed.toLowerCase();
    if (lower.startsWith('javascript:') ||
        lower.startsWith('vbscript:') ||
        lower.startsWith('data:text/html')) {
      return fallback;
    }

    try {
      final uri = Uri.parse(trimmed);
      if (uri.hasScheme) {
        final scheme = uri.scheme.toLowerCase();
        if (scheme == 'http' ||
            scheme == 'https' ||
            scheme == 'ipfs' ||
            scheme == 'daichain') {
          return trimmed;
        }
        return fallback;
      }
      // Se for caminho relativo seguro
      if (trimmed.startsWith('/') || trimmed.startsWith('./')) {
        return trimmed;
      }
      return fallback;
    } catch (_) {
      return fallback;
    }
  }

  /// Detecta se a string contém assinaturas típicas de payloads maliciosos de XSS.
  static bool hasMaliciousPayload(String? text) {
    if (text == null || text.isEmpty) return false;
    return _scriptSignatureRegex.hasMatch(text);
  }

  /// Valida e normaliza endereços EVM hexadecimais (0x + 40 caracteres hex).
  static String? sanitizeAddress(String? address) {
    if (address == null) return null;
    final clean = address.trim();
    if (_evmAddressRegex.hasMatch(clean)) {
      return clean.toLowerCase();
    }
    return null;
  }
}

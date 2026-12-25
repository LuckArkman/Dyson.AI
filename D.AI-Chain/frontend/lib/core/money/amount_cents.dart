/// Utilitário monetário determinístico baseado em centavos inteiros (Sprint 13 & Sprint 36).
/// Evita erros de arredondamento de ponto flutuante IEEE-754 e padroniza a formatação monetária (pt-BR e en).
class AmountCents {
  AmountCents._();

  /// Converte dígitos brutos para centavos inteiros.
  static int toCents(String digits) {
    if (digits.isEmpty) return 0;
    return int.tryParse(digits) ?? 0;
  }

  /// Verifica se há centavos maiores que zero.
  static bool hasValue(String digits) => toCents(digits) > 0;

  /// Adiciona um dígito estilo banco digital (da direita para esquerda).
  static String appendDigit(String digits, String digit) {
    if (!RegExp(r'^\d$').hasMatch(digit)) return digits;
    var next = digits + digit;
    next = next.replaceFirst(RegExp(r'^0+(?=\d)'), '');
    if (next.length > 15) return digits;
    return next;
  }

  /// Remove o último dígito inserido (backspace estilo banco digital).
  static String backspace(String digits) {
    if (digits.isEmpty) return '';
    return digits.substring(0, digits.length - 1);
  }

  /// Formata uma cadeia de dígitos de centavos para exibição conforme o locale (ex: '2500' -> '25,00' em pt-BR ou '25.00' em en).
  static String formatDisplay(String digits, {String locale = 'pt'}) {
    final cents = toCents(digits);
    return formatFromCents(cents, locale: locale);
  }

  /// Converte qualquer entrada numérica ou textual (ex: 1250.50, "1.250,50", "1250", 100) para centavos inteiros.
  static int parseToCents(dynamic raw) {
    if (raw == null) return 0;
    if (raw is int) return raw;
    if (raw is num) {
      return (raw * 100).round();
    }

    final s = raw.toString().trim();
    if (s.isEmpty || s == '—' || s == '…') return 0;
    if (RegExp(r'^\d+$').hasMatch(s)) return int.parse(s);

    if (s.contains(',') && s.contains('.')) {
      // Formato brasileiro com milhar: 1.250,00
      final normalized = s.replaceAll('.', '').replaceAll(',', '.');
      return _decimalToCents(normalized);
    }
    if (s.contains(',')) {
      // Formato brasileiro decimal simples: 12,50
      return _decimalToCents(s.replaceAll(',', '.'));
    }
    // Formato canônico internacional: 12.50 ou 1250.00
    return _decimalToCents(s);
  }

  static int _decimalToCents(String decimal) {
    final parts = decimal.split('.');
    final whole = int.tryParse(parts[0].replaceAll(RegExp(r'[^\d-]'), '')) ?? 0;
    final frac = parts.length > 1
        ? parts[1].padRight(2, '0').substring(0, 2)
        : '00';
    final fracN = int.tryParse(frac) ?? 0;
    final sign = whole < 0 ? -1 : 1;
    return sign * (whole.abs() * 100 + fracN);
  }

  /// Formata centavos para exibição amigável conforme o locale informado.
  /// - `pt` / `pt_BR`: `1.250,50`
  /// - `en` / `en_US`: `1,250.50`
  static String formatFromCents(
    int cents, {
    String symbol = '',
    String locale = 'pt',
  }) {
    final isEn = locale.toLowerCase().startsWith('en');
    final thousandSep = isEn ? ',' : '.';
    final decimalSep = isEn ? '.' : ',';

    final neg = cents < 0;
    final abs = cents.abs();
    final whole = abs ~/ 100;
    final frac = (abs % 100).toString().padLeft(2, '0');
    final wholeStr = _groupThousands(whole, thousandSep);
    final formatted = '${neg ? '-' : ''}$wholeStr$decimalSep$frac';

    if (symbol.isEmpty) return formatted;
    return '$symbol $formatted';
  }

  /// Formata com símbolo de moeda ou criptoativo (ex: `DTC 1.250,50` ou `R$ 1.250,50`).
  static String formatCurrency(
    int cents, {
    String currency = 'DTC',
    String locale = 'pt',
  }) {
    return formatFromCents(cents, symbol: currency, locale: locale);
  }

  /// Retorna a representação decimal canônica para APIs e RPCs (ex: `1250.50`).
  static String toCanonical(dynamic input) {
    final int cents;
    if (input is int) {
      cents = input;
    } else if (input is String) {
      cents = toCents(input);
    } else {
      cents = parseToCents(input);
    }
    final whole = cents ~/ 100;
    final frac = (cents % 100).toString().padLeft(2, '0');
    return '$whole.$frac';
  }

  static String _groupThousands(int n, [String separator = '.']) {
    final s = n.toString();
    final buf = StringBuffer();
    for (var i = 0; i < s.length; i++) {
      final fromEnd = s.length - i;
      if (i > 0 && fromEnd % 3 == 0) buf.write(separator);
      buf.write(s[i]);
    }
    return buf.toString();
  }
}

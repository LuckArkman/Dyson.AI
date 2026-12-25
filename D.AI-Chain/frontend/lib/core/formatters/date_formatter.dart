import 'package:intl/intl.dart';

/// Formatador de datas e horários determinístico e consciente de locale (Sprint 36).
/// Padroniza as saídas temporais nas páginas P0 para pt-BR e en.
class AppDateFormatter {
  AppDateFormatter._();

  /// Formata data completa (ex: pt-BR: '26/10/2026', en: '10/26/2026').
  static String formatDate(DateTime dateTime, {String locale = 'pt'}) {
    final isEn = locale.toLowerCase().startsWith('en');
    final pattern = isEn ? 'MM/dd/yyyy' : 'dd/MM/yyyy';
    return DateFormat(pattern).format(dateTime);
  }

  /// Formata data e horário com minutos (ex: pt-BR: '26/10/2026 20:45', en: '10/26/2026 08:45 PM').
  static String formatDateTime(DateTime dateTime, {String locale = 'pt'}) {
    final isEn = locale.toLowerCase().startsWith('en');
    final pattern = isEn ? 'MM/dd/yyyy hh:mm a' : 'dd/MM/yyyy HH:mm';
    return DateFormat(pattern).format(dateTime);
  }

  /// Formata data abreviada com mês em texto (ex: pt-BR: '26 out', en: 'Oct 26').
  static String formatShortDate(DateTime dateTime, {String locale = 'pt'}) {
    final isEn = locale.toLowerCase().startsWith('en');
    final pattern = isEn ? 'MMM d' : 'd MMM';
    final formatted = DateFormat(pattern, isEn ? 'en_US' : 'pt_BR').format(dateTime);
    return formatted.replaceAll('.', '');
  }

  /// Formata apenas horário (ex: pt-BR: '20:45', en: '08:45 PM').
  static String formatTime(DateTime dateTime, {String locale = 'pt'}) {
    final isEn = locale.toLowerCase().startsWith('en');
    final pattern = isEn ? 'hh:mm a' : 'HH:mm';
    return DateFormat(pattern).format(dateTime);
  }

  /// Formata tempo relativo amigável (ex: 'Agora', 'há 5 min', '5 min ago').
  static String formatRelative(
    DateTime dateTime, {
    DateTime? now,
    String locale = 'pt',
  }) {
    final isEn = locale.toLowerCase().startsWith('en');
    final current = now ?? DateTime.now();
    final diff = current.difference(dateTime);

    if (diff.inSeconds < 60) {
      return isEn ? 'Just now' : 'Agora mesmo';
    }
    if (diff.inMinutes < 60) {
      final m = diff.inMinutes;
      return isEn ? '$m min ago' : 'há $m min';
    }
    if (diff.inHours < 24) {
      final h = diff.inHours;
      return isEn ? '$h h ago' : 'há $h h';
    }
    final d = diff.inDays;
    if (d == 1) {
      return isEn ? 'Yesterday' : 'Ontem';
    }
    if (d < 7) {
      return isEn ? '$d days ago' : 'há $d dias';
    }
    return formatDate(dateTime, locale: locale);
  }
}

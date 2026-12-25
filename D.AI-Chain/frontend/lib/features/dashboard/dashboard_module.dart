import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

/// Coluna preferencial para posicionamento no layout Desktop de 2 colunas.
enum DashboardColumn {
  /// Coluna principal (esquerda / maior largura)
  main,

  /// Coluna lateral (direita / widgets de apoio, tickers e status)
  side,
}

/// Interface canônica para widgets modulares e plugáveis do Dashboard (Sprint 17 • D01).
abstract class DashboardModule {
  /// Identificador único do módulo (ex.: 'balance_hero', 'quick_actions')
  String get id;

  /// Título legível do módulo
  String get title;

  /// Prioridade de ordenação no layout (valores menores aparecem primeiro)
  int get priority;

  /// Coluna preferencial para layout desktop
  DashboardColumn get preferredColumn;

  /// Constrói o widget com acesso reativo aos providers via [WidgetRef].
  Widget build(BuildContext context, WidgetRef ref);
}

import 'package:equatable/equatable.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

/// Configuração de Modo Manutenção da Aplicação (C05 • Sprint 32).
class MaintenanceState extends Equatable {
  const MaintenanceState({
    this.isUnderMaintenance = const bool.fromEnvironment(
      'MAINTENANCE_MODE',
      defaultValue: false,
    ),
    this.title = 'Manutenção Programada em Andamento',
    this.message =
        'Estamos realizando atualizações essenciais na infraestrutura de validadores da DAI Chain. Nossos serviços serão normalizados em breve.',
    this.estimatedReturn = 'Previsão de retorno em 30 minutos',
    this.supportContact = 'suporte@daichain.org',
  });

  /// Indica se a plataforma está sob manutenção global.
  final bool isUnderMaintenance;

  /// Título de aviso na tela de manutenção.
  final String title;

  /// Mensagem detalhada para os usuários.
  final String message;

  /// Estimativa de retorno dos serviços.
  final String estimatedReturn;

  /// Canal de contato para dúvidas urgentes.
  final String supportContact;

  MaintenanceState copyWith({
    bool? isUnderMaintenance,
    String? title,
    String? message,
    String? estimatedReturn,
    String? supportContact,
  }) {
    return MaintenanceState(
      isUnderMaintenance: isUnderMaintenance ?? this.isUnderMaintenance,
      title: title ?? this.title,
      message: message ?? this.message,
      estimatedReturn: estimatedReturn ?? this.estimatedReturn,
      supportContact: supportContact ?? this.supportContact,
    );
  }

  @override
  List<Object?> get props => [
        isUnderMaintenance,
        title,
        message,
        estimatedReturn,
        supportContact,
      ];
}

/// Notifier para alternância de manutenção em tempo de execução (usado em testes e painel admin).
class MaintenanceNotifier extends StateNotifier<MaintenanceState> {
  MaintenanceNotifier([MaintenanceState? initial])
      : super(initial ?? const MaintenanceState());

  void setMaintenance(bool value, {String? customMessage}) {
    state = state.copyWith(
      isUnderMaintenance: value,
      message: customMessage ?? state.message,
    );
  }
}

/// Provedor global do estado de manutenção.
final maintenanceModeProvider =
    StateNotifierProvider<MaintenanceNotifier, MaintenanceState>((ref) {
  return MaintenanceNotifier();
});

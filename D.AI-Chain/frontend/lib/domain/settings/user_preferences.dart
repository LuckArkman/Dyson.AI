import 'package:equatable/equatable.dart';
import 'package:flutter/material.dart';

/// Modelo de preferências do usuário (C02 • Sprint 31).
class UserPreferences extends Equatable {
  const UserPreferences({
    this.locale = const Locale('pt'),
    this.themeMode = ThemeMode.dark,
    this.fiatCurrency = 'USD',
    this.enableSoundEffects = true,
    this.developerMode = false,
  });

  /// Idioma ativo da aplicação (padrão institucional: pt-BR / pt).
  final Locale locale;

  /// Modo do tema visual (padrão: dark).
  final ThemeMode themeMode;

  /// Moeda fiduciária de exibição das cotações (USD ou BRL).
  final String fiatCurrency;

  /// Efeitos sonoros / feedback haptico na web.
  final bool enableSoundEffects;

  /// Modo desenvolvedor para visualização de payloads e blocos brutos.
  final bool developerMode;

  /// Identificador simples de linguagem (ex: 'pt' ou 'en').
  String get languageCode => locale.languageCode;

  UserPreferences copyWith({
    Locale? locale,
    ThemeMode? themeMode,
    String? fiatCurrency,
    bool? enableSoundEffects,
    bool? developerMode,
  }) {
    return UserPreferences(
      locale: locale ?? this.locale,
      themeMode: themeMode ?? this.themeMode,
      fiatCurrency: fiatCurrency ?? this.fiatCurrency,
      enableSoundEffects: enableSoundEffects ?? this.enableSoundEffects,
      developerMode: developerMode ?? this.developerMode,
    );
  }

  Map<String, dynamic> toJson() {
    return {
      'languageCode': locale.languageCode,
      'themeMode': themeMode.name,
      'fiatCurrency': fiatCurrency,
      'enableSoundEffects': enableSoundEffects,
      'developerMode': developerMode,
    };
  }

  factory UserPreferences.fromJson(Map<String, dynamic> json) {
    final lang = json['languageCode'] as String? ?? 'pt';
    final themeStr = json['themeMode'] as String? ?? 'dark';
    final theme = switch (themeStr) {
      'light' => ThemeMode.light,
      'system' => ThemeMode.system,
      _ => ThemeMode.dark,
    };

    return UserPreferences(
      locale: Locale(lang),
      themeMode: theme,
      fiatCurrency: json['fiatCurrency'] as String? ?? 'USD',
      enableSoundEffects: json['enableSoundEffects'] as bool? ?? true,
      developerMode: json['developerMode'] as bool? ?? false,
    );
  }

  @override
  List<Object?> get props => [
        locale,
        themeMode,
        fiatCurrency,
        enableSoundEffects,
        developerMode,
      ];
}

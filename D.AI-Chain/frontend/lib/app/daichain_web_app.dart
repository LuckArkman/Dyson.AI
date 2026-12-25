import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../core/config/app_config.dart';
import '../data/repositories/settings_repository.dart';
import '../l10n/app_localizations.dart';
import '../ui/theme/daichain_theme.dart';
import 'router.dart';

class DaiChainWebApp extends ConsumerWidget {
  const DaiChainWebApp({super.key});

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final router = ref.watch(appRouterProvider);
    final activeLocale = ref.watch(currentLocaleProvider);
    final activeThemeMode = ref.watch(currentThemeModeProvider);

    return MaterialApp.router(
      title: AppConfig.current.appName,
      debugShowCheckedModeBanner: false,
      theme: DaiChainTheme.dark,
      darkTheme: DaiChainTheme.dark,
      themeMode: activeThemeMode,
      locale: activeLocale,
      localizationsDelegates: AppLocalizations.localizationsDelegates,
      supportedLocales: AppLocalizations.supportedLocales,
      routerConfig: router,
    );
  }
}

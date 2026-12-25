import 'package:flutter/material.dart';

import '../theme/daichain_theme.dart';

/// Componente para carregamento diferido (lazy loading / deferred import)
/// de módulos e rotas secundárias no Flutter Web (Sprint 37).
class DeferredRouteLoader extends StatefulWidget {
  const DeferredRouteLoader({
    super.key,
    required this.loader,
    required this.builder,
    this.loadingMessage,
  });

  /// Função assíncrona gerada pelo compilador Dart (ex: `module.loadLibrary()`).
  final Future<void> Function() loader;

  /// Construtor que instancia a página após a resolução do chunk JS.
  final Widget Function() builder;

  /// Mensagem opcional de carregamento acessível.
  final String? loadingMessage;

  @override
  State<DeferredRouteLoader> createState() => _DeferredRouteLoaderState();
}

class _DeferredRouteLoaderState extends State<DeferredRouteLoader> {
  late Future<void> _loadingFuture;

  @override
  void initState() {
    super.initState();
    _loadingFuture = widget.loader();
  }

  @override
  Widget build(BuildContext context) {
    return FutureBuilder<void>(
      future: _loadingFuture,
      builder: (context, snapshot) {
        if (snapshot.connectionState == ConnectionState.done) {
          if (snapshot.hasError) {
            return Scaffold(
              backgroundColor: DaiChainColors.slate,
              body: Center(
                child: Padding(
                  padding: const EdgeInsets.all(24),
                  child: Column(
                    mainAxisSize: MainAxisSize.min,
                    children: [
                      const Icon(
                        Icons.cloud_off_rounded,
                        color: DaiChainColors.danger,
                        size: 48,
                      ),
                      const SizedBox(height: 16),
                      const Text(
                        'Falha ao carregar módulo',
                        style: TextStyle(
                          color: Colors.white,
                          fontSize: 18,
                          fontWeight: FontWeight.bold,
                        ),
                      ),
                      const SizedBox(height: 8),
                      Text(
                        'Não foi possível transferir o chunk necessário para esta rota: ${snapshot.error}',
                        textAlign: TextAlign.center,
                        style: const TextStyle(
                          color: DaiChainColors.mist,
                          fontSize: 14,
                        ),
                      ),
                    ],
                  ),
                ),
              ),
            );
          }
          return widget.builder();
        }

        return Scaffold(
          backgroundColor: DaiChainColors.slate,
          body: Center(
            child: Column(
              mainAxisSize: MainAxisSize.min,
              children: [
                const SizedBox(
                  width: 36,
                  height: 36,
                  child: CircularProgressIndicator(
                    strokeWidth: 2.5,
                    color: DaiChainColors.gold,
                  ),
                ),
                if (widget.loadingMessage != null) ...[
                  const SizedBox(height: 16),
                  Text(
                    widget.loadingMessage!,
                    style: const TextStyle(
                      color: DaiChainColors.mist,
                      fontSize: 13,
                    ),
                  ),
                ],
              ],
            ),
          ),
        );
      },
    );
  }
}

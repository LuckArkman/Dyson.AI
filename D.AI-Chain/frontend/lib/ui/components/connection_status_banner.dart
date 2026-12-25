import 'package:flutter/material.dart';
import 'package:google_fonts/google_fonts.dart';

import '../theme/daichain_theme.dart';

/// Banner de status de conexão e API down (D06).
/// Exibido no topo da aplicação quando a conexão física é interrompida
/// ou o nó Orquestrador da DAI Chain está inacessível.
class ConnectionStatusBanner extends StatelessWidget {
  const ConnectionStatusBanner({
    super.key,
    required this.isOnline,
    required this.isApiReachable,
    this.isChecking = false,
    this.errorMessage,
    this.onRetry,
    this.onDismiss,
  });

  final bool isOnline;
  final bool isApiReachable;
  final bool isChecking;
  final String? errorMessage;
  final VoidCallback? onRetry;
  final VoidCallback? onDismiss;

  @override
  Widget build(BuildContext context) {
    final isNetworkOffline = !isOnline;
    final message = isNetworkOffline
        ? 'Sem conexão com a internet. O aplicativo está operando em modo offline.'
        : 'Nó Orquestrador desconectado (API offline). Operando com dados locais e cache da sessão.';

    return Semantics(
      label: 'connection_status_banner',
      container: true,
      child: Container(
        width: double.infinity,
        padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 10),
        decoration: BoxDecoration(
          color: isNetworkOffline
              ? DaiChainColors.danger.withValues(alpha: 0.95)
              : const Color(0xFFC05621).withValues(alpha: 0.95), // Tom âmbar/laranja escuro de alerta
          border: const Border(
            bottom: BorderSide(
              color: Colors.white24,
              width: 1,
            ),
          ),
          boxShadow: [
            BoxShadow(
              color: Colors.black.withValues(alpha: 0.3),
              blurRadius: 8,
              offset: const Offset(0, 2),
            ),
          ],
        ),
        child: Row(
          children: [
            Icon(
              isNetworkOffline
                  ? Icons.wifi_off_rounded
                  : Icons.cloud_off_rounded,
              color: Colors.white,
              size: 20,
            ),
            const SizedBox(width: 12),
            Expanded(
              child: Text(
                message,
                style: GoogleFonts.outfit(
                  fontSize: 13,
                  fontWeight: FontWeight.w600,
                  color: Colors.white,
                ),
              ),
            ),
            if (onRetry != null || isChecking) ...[
              const SizedBox(width: 8),
              TextButton(
                key: const Key('connection_banner_retry_button'),
                onPressed: isChecking ? null : onRetry,
                style: TextButton.styleFrom(
                  foregroundColor: Colors.white,
                  backgroundColor: Colors.white.withValues(alpha: 0.15),
                  padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 6),
                  shape: RoundedRectangleBorder(
                    borderRadius: BorderRadius.circular(6),
                  ),
                ),
                child: isChecking
                    ? const SizedBox(
                        width: 14,
                        height: 14,
                        child: CircularProgressIndicator(
                          strokeWidth: 2,
                          color: Colors.white,
                        ),
                      )
                    : Text(
                        'Reconectar',
                        style: GoogleFonts.outfit(
                          fontSize: 12,
                          fontWeight: FontWeight.bold,
                        ),
                      ),
              ),
            ],
            if (onDismiss != null) ...[
              const SizedBox(width: 4),
              IconButton(
                key: const Key('connection_banner_dismiss_button'),
                icon: const Icon(Icons.close_rounded, size: 18, color: Colors.white70),
                tooltip: 'Dispensar aviso',
                onPressed: onDismiss,
              ),
            ],
          ],
        ),
      ),
    );
  }
}

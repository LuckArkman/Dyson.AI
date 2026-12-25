import 'package:flutter/material.dart';
import 'glass_panel.dart';

/// Componente de Skeleton Loading para o portfólio de saldos (Sprint 13).
/// Evita saltos bruscos de layout (layout shift) durante o carregamento de rede.
class BalanceSkeleton extends StatelessWidget {
  const BalanceSkeleton({super.key});

  @override
  Widget build(BuildContext context) {
    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        // Skeleton do Card de Saldo Consolidado
        GlassPanel(
          padding: const EdgeInsets.all(24),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              _SkeletonBlock(width: 140, height: 16),
              const SizedBox(height: 12),
              _SkeletonBlock(width: 220, height: 36),
              const SizedBox(height: 8),
              _SkeletonBlock(width: 180, height: 14),
            ],
          ),
        ),
        const SizedBox(height: 16),

        // Skeletons dos Cards de Ativos Individuais
        for (int i = 0; i < 3; i++) ...[
          GlassPanel(
            padding: const EdgeInsets.symmetric(horizontal: 20, vertical: 16),
            child: Row(
              children: [
                Container(
                  width: 44,
                  height: 44,
                  decoration: BoxDecoration(
                    color: Colors.white.withValues(alpha: 0.05),
                    borderRadius: BorderRadius.circular(12),
                  ),
                ),
                const SizedBox(width: 16),
                Expanded(
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      _SkeletonBlock(width: 100, height: 16),
                      const SizedBox(height: 6),
                      _SkeletonBlock(width: 60, height: 12),
                    ],
                  ),
                ),
                Column(
                  crossAxisAlignment: CrossAxisAlignment.end,
                  children: [
                    _SkeletonBlock(width: 90, height: 18),
                    const SizedBox(height: 6),
                    _SkeletonBlock(width: 50, height: 12),
                  ],
                ),
              ],
            ),
          ),
          const SizedBox(height: 12),
        ],
      ],
    );
  }
}

class _SkeletonBlock extends StatelessWidget {
  const _SkeletonBlock({
    required this.width,
    required this.height,
  });

  final double width;
  final double height;

  @override
  Widget build(BuildContext context) {
    return Container(
      width: width,
      height: height,
      decoration: BoxDecoration(
        color: Colors.white.withValues(alpha: 0.08),
        borderRadius: BorderRadius.circular(height / 3),
      ),
    );
  }
}

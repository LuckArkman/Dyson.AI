import 'package:flutter/material.dart';
import 'package:google_fonts/google_fonts.dart';

import '../theme/daichain_theme.dart';

class PrimaryButton extends StatelessWidget {
  const PrimaryButton({
    super.key,
    required this.label,
    required this.onPressed,
    this.loading = false,
    this.expanded = true,
    this.icon,
    this.focusNode,
    this.autofocus = false,
    this.semanticsLabel,
  });

  final String label;
  final VoidCallback? onPressed;
  final bool loading;
  final bool expanded;
  final IconData? icon;
  final FocusNode? focusNode;
  final bool autofocus;
  final String? semanticsLabel;

  @override
  Widget build(BuildContext context) {
    final effectiveOnPressed = loading ? null : onPressed;

    Widget content = loading
        ? const SizedBox(
            width: 22,
            height: 22,
            child: CircularProgressIndicator(
              strokeWidth: 2,
              color: DaiChainColors.slate,
            ),
          )
        : Row(
            mainAxisSize: MainAxisSize.min,
            mainAxisAlignment: MainAxisAlignment.center,
            children: [
              if (icon != null) ...[
                Icon(icon, size: 18, color: DaiChainColors.slate),
                const SizedBox(width: 8),
              ],
              Flexible(
                child: Text(
                  label,
                  overflow: TextOverflow.ellipsis,
                  style: GoogleFonts.outfit(
                    fontWeight: FontWeight.w600,
                    fontSize: 16,
                    color: effectiveOnPressed == null && !loading
                        ? DaiChainColors.mist.withValues(alpha: 0.6)
                        : DaiChainColors.slate,
                  ),
                ),
              ),
            ],
          );

    final button = Semantics(
      button: true,
      enabled: effectiveOnPressed != null,
      label: semanticsLabel ?? label,
      child: FilledButton(
        focusNode: focusNode,
        autofocus: autofocus,
        onPressed: effectiveOnPressed,
        style: ButtonStyle(
          backgroundColor: WidgetStateProperty.resolveWith((states) {
            if (states.contains(WidgetState.disabled)) {
              return DaiChainColors.gold.withValues(alpha: 0.35);
            }
            return DaiChainColors.gold;
          }),
          padding: const WidgetStatePropertyAll(
            EdgeInsets.symmetric(horizontal: 24, vertical: 14),
          ),
          shape: WidgetStateProperty.resolveWith((states) {
            final isFocused = states.contains(WidgetState.focused);
            return RoundedRectangleBorder(
              borderRadius: BorderRadius.circular(14),
              side: isFocused
                  ? const BorderSide(color: Colors.white, width: 2)
                  : BorderSide.none,
            );
          }),
        ),
        child: content,
      ),
    );

    if (!expanded) return button;
    return SizedBox(width: double.infinity, child: button);
  }
}

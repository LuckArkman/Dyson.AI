import 'package:flutter/material.dart';
import 'package:google_fonts/google_fonts.dart';

/// Linguagem visual DaiChain / Aethom: teal profundo e slate com acentos em ouro.
class DaiChainColors {
  static const deepTeal = Color(0xFF0A3D3F);
  static const slate = Color(0xFF1A2332);
  static const slateMid = Color(0xFF243044);
  static const mist = Color(0xFFB8C5C6);
  static const gold = Color(0xFFC9A227);
  static const goldSoft = Color(0xFFE8D48B);
  static const glass = Color(0x33FFFFFF);
  static const glassBorder = Color(0x44FFFFFF);
  static const danger = Color(0xFFC45C5C);
  static const success = Color(0xFF3D9B7A);
  static const warning = Color(0xFFD4A017);
}

class DaiChainTheme {
  static ThemeData get dark {
    final base = ThemeData(
      useMaterial3: true,
      brightness: Brightness.dark,
      scaffoldBackgroundColor: DaiChainColors.slate,
      colorScheme: const ColorScheme.dark(
        primary: DaiChainColors.gold,
        secondary: DaiChainColors.deepTeal,
        surface: DaiChainColors.slateMid,
        error: DaiChainColors.danger,
        onPrimary: DaiChainColors.slate,
        onSecondary: Colors.white,
        onSurface: DaiChainColors.mist,
        onError: Colors.white,
      ),
    );
    return base.copyWith(
      textTheme: GoogleFonts.outfitTextTheme(base.textTheme).apply(
        bodyColor: DaiChainColors.mist,
        displayColor: Colors.white,
      ),
      primaryTextTheme:
          GoogleFonts.spaceGroteskTextTheme(base.primaryTextTheme),
      appBarTheme: AppBarTheme(
        backgroundColor: Colors.transparent,
        elevation: 0,
        centerTitle: true,
        titleTextStyle: GoogleFonts.spaceGrotesk(
          fontSize: 20,
          fontWeight: FontWeight.w600,
          color: Colors.white,
        ),
      ),
      navigationRailTheme: NavigationRailThemeData(
        backgroundColor: DaiChainColors.slateMid.withValues(alpha: 0.95),
        indicatorColor: DaiChainColors.gold.withValues(alpha: 0.25),
        selectedIconTheme: const IconThemeData(color: DaiChainColors.goldSoft),
        unselectedIconTheme: const IconThemeData(color: DaiChainColors.mist),
        selectedLabelTextStyle: GoogleFonts.outfit(
          fontSize: 13,
          fontWeight: FontWeight.w600,
          color: DaiChainColors.goldSoft,
        ),
        unselectedLabelTextStyle: GoogleFonts.outfit(
          fontSize: 13,
          fontWeight: FontWeight.w500,
          color: DaiChainColors.mist,
        ),
      ),
      navigationBarTheme: NavigationBarThemeData(
        backgroundColor: DaiChainColors.slateMid.withValues(alpha: 0.95),
        indicatorColor: DaiChainColors.gold.withValues(alpha: 0.25),
        iconTheme: WidgetStateProperty.resolveWith((states) {
          if (states.contains(WidgetState.selected)) {
            return const IconThemeData(color: DaiChainColors.goldSoft);
          }
          return const IconThemeData(color: DaiChainColors.mist);
        }),
        labelTextStyle: WidgetStateProperty.resolveWith((states) {
          if (states.contains(WidgetState.selected)) {
            return GoogleFonts.outfit(
              fontSize: 12,
              fontWeight: FontWeight.w600,
              color: DaiChainColors.goldSoft,
            );
          }
          return GoogleFonts.outfit(
            fontSize: 12,
            fontWeight: FontWeight.w500,
            color: DaiChainColors.mist,
          );
        }),
      ),
      focusColor: DaiChainColors.gold.withValues(alpha: 0.25),
      filledButtonTheme: FilledButtonThemeData(
        style: FilledButton.styleFrom(
          backgroundColor: DaiChainColors.gold,
          foregroundColor: DaiChainColors.slate,
          padding: const EdgeInsets.symmetric(horizontal: 24, vertical: 14),
          shape: RoundedRectangleBorder(
            borderRadius: BorderRadius.circular(14),
          ),
          textStyle: GoogleFonts.outfit(fontWeight: FontWeight.w600),
        ),
      ),
      elevatedButtonTheme: ElevatedButtonThemeData(
        style: ButtonStyle(
          shape: WidgetStateProperty.resolveWith((states) {
            final isFocused = states.contains(WidgetState.focused);
            return RoundedRectangleBorder(
              borderRadius: BorderRadius.circular(12),
              side: isFocused
                  ? const BorderSide(color: Colors.white, width: 2)
                  : BorderSide.none,
            );
          }),
        ),
      ),
      outlinedButtonTheme: OutlinedButtonThemeData(
        style: ButtonStyle(
          shape: WidgetStateProperty.resolveWith((states) {
            final isFocused = states.contains(WidgetState.focused);
            return RoundedRectangleBorder(
              borderRadius: BorderRadius.circular(10),
              side: isFocused
                  ? const BorderSide(color: DaiChainColors.gold, width: 2)
                  : const BorderSide(color: Colors.white12),
            );
          }),
        ),
      ),
      inputDecorationTheme: InputDecorationTheme(
        filled: true,
        fillColor: DaiChainColors.glass,
        hintStyle: const TextStyle(color: Color(0xFF94A3B8)),
        labelStyle: const TextStyle(color: DaiChainColors.mist),
        border: OutlineInputBorder(
          borderRadius: BorderRadius.circular(14),
          borderSide: const BorderSide(color: DaiChainColors.glassBorder),
        ),
        enabledBorder: OutlineInputBorder(
          borderRadius: BorderRadius.circular(14),
          borderSide: const BorderSide(color: DaiChainColors.glassBorder),
        ),
        focusedBorder: OutlineInputBorder(
          borderRadius: BorderRadius.circular(14),
          borderSide: const BorderSide(color: DaiChainColors.gold, width: 2.0),
        ),
      ),
    );
  }

  static BoxDecoration get atmosphere => const BoxDecoration(
        gradient: LinearGradient(
          begin: Alignment.topLeft,
          end: Alignment.bottomRight,
          colors: [
            Color(0xFF0A3D3F),
            Color(0xFF1A2332),
            Color(0xFF121820),
          ],
        ),
      );
}

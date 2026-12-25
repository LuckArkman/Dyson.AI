import 'package:flutter/material.dart';
import 'package:google_fonts/google_fonts.dart';

/// Linguagem visual Aethom / DAI Chain: slate + teal profundo + ouro.
class AethomColors {
  static const deepTeal = Color(0xFF0A3D3F);
  static const slate = Color(0xFF1A2332);
  static const slateMid = Color(0xFF243044);
  static const mist = Color(0xFFB8C5C6);
  static const gold = Color(0xFFC9A227);
  static const goldSoft = Color(0xFFE8D48B);
  static const glass = Color(0x33FFFFFF);
  static const glassBorder = Color(0x44FFFFFF);
}

class AethomTheme {
  static ThemeData get dark {
    final base = ThemeData(
      useMaterial3: true,
      brightness: Brightness.dark,
      scaffoldBackgroundColor: AethomColors.slate,
      colorScheme: const ColorScheme.dark(
        primary: AethomColors.gold,
        secondary: AethomColors.deepTeal,
        surface: AethomColors.slateMid,
        onPrimary: AethomColors.slate,
        onSecondary: Colors.white,
        onSurface: AethomColors.mist,
      ),
    );
    return base.copyWith(
      textTheme: GoogleFonts.outfitTextTheme(base.textTheme).apply(
        bodyColor: AethomColors.mist,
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
    );
  }

  static BoxDecoration get atmosphere => const BoxDecoration(
        gradient: LinearGradient(
          begin: Alignment.topLeft,
          end: Alignment.bottomRight,
          colors: [
            Color(0xFF061018),
            AethomColors.slate,
            AethomColors.deepTeal,
          ],
        ),
      );
}

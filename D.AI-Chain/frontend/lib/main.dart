import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:google_fonts/google_fonts.dart';

import 'app/daichain_web_app.dart';

void main() {
  WidgetsFlutterBinding.ensureInitialized();
  // Garante renderização imediata de texto mesmo sem conexão externa para fontes
  GoogleFonts.config.allowRuntimeFetching = false;
  runApp(const ProviderScope(child: DaiChainWebApp()));
}

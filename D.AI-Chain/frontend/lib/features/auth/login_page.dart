import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:go_router/go_router.dart';
import 'package:google_fonts/google_fonts.dart';

import '../../core/config/app_config.dart';
import '../../data/repositories/auth_repository.dart';
import '../../l10n/app_localizations.dart';
import '../../ui/components/glass_panel.dart';
import '../../ui/components/primary_button.dart';
import '../../ui/theme/daichain_theme.dart';
import '../legal/legal_footer.dart';
import 'auth_validators.dart';

class LoginPage extends ConsumerStatefulWidget {
  const LoginPage({super.key});

  @override
  ConsumerState<LoginPage> createState() => _LoginPageState();
}

class _LoginPageState extends ConsumerState<LoginPage> {
  final _formKey = GlobalKey<FormState>();
  final _emailController = TextEditingController();
  final _passwordController = TextEditingController();
  bool _obscurePassword = true;

  @override
  void dispose() {
    _emailController.dispose();
    _passwordController.dispose();
    super.dispose();
  }

  Future<void> _submit() async {
    if (!_formKey.currentState!.validate()) return;

    final success = await ref.read(authStateProvider.notifier).login(
          _emailController.text,
          _passwordController.text,
        );

    if (success && mounted) {
      String? from;
      try {
        from = GoRouterState.of(context).uri.queryParameters['from'];
      } catch (_) {
        // Suporta testes de widgets isolados sem GoRouterState
      }
      try {
        if (from != null && from.isNotEmpty) {
          context.go(from);
        } else {
          context.go('/');
        }
      } catch (_) {}
    }
  }

  @override
  Widget build(BuildContext context) {
    final cfg = AppConfig.current;
    final authState = ref.watch(authStateProvider);
    final l10n = AppLocalizations.of(context);
    final loginTitle = l10n?.loginTitle ?? 'Entrar na Sessão';
    final loginSubtitle = l10n?.loginSubtitle ??
        'Autentique-se com sua conta de acesso do Orquestrador. Suas chaves de carteira on-chain permanecem segregadas.';
    final emailLabel = l10n?.emailLabel ?? 'E-mail';
    final emailHint = l10n?.emailHint ?? 'seu.email@exemplo.com';
    final passwordLabel = l10n?.passwordLabel ?? 'Senha';
    final passwordHint = l10n?.passwordHint ?? '••••••••';
    final forgotPassword = l10n?.forgotPassword ?? 'Esqueceu a senha?';
    final loginButton = l10n?.loginButton ?? 'Acessar Conta';
    final noAccountQuestion = l10n?.noAccountQuestion ?? 'Não possui conta de acesso? ';
    final createAccountLink = l10n?.createAccountLink ?? 'Cadastre-se';
    final emailSemantics = l10n != null && l10n.localeName == 'en'
        ? 'Email for authentication'
        : 'E-mail para autenticação';
    final passwordSemantics = l10n != null && l10n.localeName == 'en'
        ? 'Account password'
        : 'Senha da conta';
    final submitSemantics = l10n != null && l10n.localeName == 'en'
        ? 'Sign In to Account'
        : 'Acessar Conta de Usuário';
    final forgotPasswordSemantics = l10n != null && l10n.localeName == 'en'
        ? 'Forgot password? Recover account'
        : 'Esqueceu a senha? Recuperar conta';
    final registerPromptSemantics = l10n != null && l10n.localeName == 'en'
        ? "Don't have an account? Register on network"
        : 'Não possui conta? Cadastre-se na rede';

    return Scaffold(
      body: Container(
        width: double.infinity,
        height: double.infinity,
        decoration: DaiChainTheme.atmosphere,
        child: SafeArea(
          child: Center(
            child: SingleChildScrollView(
              padding: const EdgeInsets.symmetric(horizontal: 24, vertical: 32),
              child: ConstrainedBox(
                constraints: const BoxConstraints(maxWidth: 460),
                child: Column(
                  mainAxisSize: MainAxisSize.min,
                  children: [
                    // Monograma e Marca Aethom
                    Container(
                      width: 56,
                      height: 56,
                      decoration: BoxDecoration(
                        shape: BoxShape.circle,
                        gradient: const LinearGradient(
                          colors: [DaiChainColors.gold, DaiChainColors.deepTeal],
                        ),
                        boxShadow: [
                          BoxShadow(
                            color: DaiChainColors.gold.withValues(alpha: 0.3),
                            blurRadius: 16,
                          ),
                        ],
                      ),
                      child: Center(
                        child: Text(
                          'A',
                          style: GoogleFonts.spaceGrotesk(
                            fontSize: 28,
                            fontWeight: FontWeight.bold,
                            color: DaiChainColors.slate,
                          ),
                        ),
                      ),
                    ),
                    const SizedBox(height: 16),
                    Text(
                      cfg.appName,
                      style: GoogleFonts.spaceGrotesk(
                        fontSize: 28,
                        fontWeight: FontWeight.bold,
                        color: Colors.white,
                      ),
                    ),
                    Text(
                      '${cfg.productLine} — Conta de Acesso',
                      style: GoogleFonts.outfit(
                        fontSize: 14,
                        color: DaiChainColors.mist,
                      ),
                    ),
                    const SizedBox(height: 24),

                    // Formulário em GlassPanel
                    GlassPanel(
                      padding: const EdgeInsets.all(28),
                      child: Form(
                        key: _formKey,
                        child: Column(
                          crossAxisAlignment: CrossAxisAlignment.stretch,
                          children: [
                            Text(
                              loginTitle,
                              style: GoogleFonts.spaceGrotesk(
                                fontSize: 20,
                                fontWeight: FontWeight.w600,
                                color: DaiChainColors.goldSoft,
                              ),
                            ),
                            const SizedBox(height: 6),
                            Text(
                              loginSubtitle,
                              style: GoogleFonts.outfit(
                                fontSize: 13,
                                color: DaiChainColors.mist.withValues(alpha: 0.8),
                              ),
                            ),
                            const SizedBox(height: 20),

                            if (authState.hasError) ...[
                              Container(
                                padding: const EdgeInsets.all(12),
                                decoration: BoxDecoration(
                                  color: DaiChainColors.danger.withValues(alpha: 0.15),
                                  borderRadius: BorderRadius.circular(10),
                                  border: Border.all(
                                    color: DaiChainColors.danger.withValues(alpha: 0.5),
                                  ),
                                ),
                                child: Row(
                                  children: [
                                    const Icon(
                                      Icons.error_outline_rounded,
                                      color: DaiChainColors.danger,
                                      size: 18,
                                    ),
                                    const SizedBox(width: 8),
                                    Expanded(
                                      child: Text(
                                        authState.errorMessage!,
                                        style: GoogleFonts.outfit(
                                          fontSize: 13,
                                          color: Colors.white,
                                        ),
                                      ),
                                    ),
                                  ],
                                ),
                              ),
                              const SizedBox(height: 16),
                            ],

                            // Campo E-mail
                            Text(
                              emailLabel,
                              style: GoogleFonts.outfit(
                                fontSize: 13,
                                fontWeight: FontWeight.w500,
                                color: DaiChainColors.mist,
                              ),
                            ),
                            const SizedBox(height: 6),
                            Semantics(
                              textField: true,
                              label: emailSemantics,
                              child: TextFormField(
                                key: const Key('login_email_field'),
                                controller: _emailController,
                                keyboardType: TextInputType.emailAddress,
                                textInputAction: TextInputAction.next,
                                validator: AuthValidators.validateEmail,
                                style: const TextStyle(color: Colors.white),
                                decoration: InputDecoration(
                                  hintText: emailHint,
                                  prefixIcon: const Icon(
                                    Icons.email_outlined,
                                    color: DaiChainColors.mist,
                                    size: 20,
                                  ),
                                ),
                              ),
                            ),
                            const SizedBox(height: 16),

                            // Campo Senha com link de recuperação
                            Row(
                              mainAxisAlignment: MainAxisAlignment.spaceBetween,
                              children: [
                                Text(
                                  passwordLabel,
                                  style: GoogleFonts.outfit(
                                    fontSize: 13,
                                    fontWeight: FontWeight.w500,
                                    color: DaiChainColors.mist,
                                  ),
                                ),
                                Flexible(
                                  child: Semantics(
                                    container: true,
                                    excludeSemantics: true,
                                    button: true,
                                    label: forgotPasswordSemantics,
                                    child: InkWell(
                                      key: const Key('login_forgot_password_button'),
                                      onTap: () {
                                        ref.read(authStateProvider.notifier).clearError();
                                        try {
                                          context.go('/auth/recovery');
                                        } catch (_) {}
                                      },
                                      child: Text(
                                        forgotPassword,
                                        style: GoogleFonts.outfit(
                                          fontSize: 12,
                                          fontWeight: FontWeight.w500,
                                          color: DaiChainColors.goldSoft,
                                        ),
                                        overflow: TextOverflow.ellipsis,
                                      ),
                                    ),
                                  ),
                                ),
                              ],
                            ),
                            const SizedBox(height: 6),
                            Semantics(
                              textField: true,
                              label: passwordSemantics,
                              child: TextFormField(
                                key: const Key('login_password_field'),
                                controller: _passwordController,
                                obscureText: _obscurePassword,
                                textInputAction: TextInputAction.done,
                                onFieldSubmitted: (_) => _submit(),
                                validator: AuthValidators.validatePassword,
                                style: const TextStyle(color: Colors.white),
                                decoration: InputDecoration(
                                  hintText: passwordHint,
                                  prefixIcon: const Icon(
                                    Icons.lock_outline_rounded,
                                    color: DaiChainColors.mist,
                                    size: 20,
                                  ),
                                  suffixIcon: IconButton(
                                    tooltip: _obscurePassword
                                        ? 'Mostrar senha'
                                        : 'Ocultar senha',
                                    icon: Icon(
                                      _obscurePassword
                                          ? Icons.visibility_outlined
                                          : Icons.visibility_off_outlined,
                                      color: DaiChainColors.mist,
                                      size: 18,
                                    ),
                                    onPressed: () => setState(
                                      () => _obscurePassword = !_obscurePassword,
                                    ),
                                  ),
                                ),
                              ),
                            ),
                            const SizedBox(height: 24),

                            // Botão de Ação
                            PrimaryButton(
                              label: loginButton,
                              semanticsLabel: submitSemantics,
                              loading: authState.isLoading,
                              onPressed: _submit,
                            ),
                            const SizedBox(height: 16),

                            // Alternar para Registro
                            Center(
                              child: Semantics(
                                button: true,
                                label: registerPromptSemantics,
                                child: TextButton(
                                  onPressed: () {
                                    ref.read(authStateProvider.notifier).clearError();
                                    try {
                                      context.go('/auth/register');
                                    } catch (_) {}
                                  },
                                  child: Text.rich(
                                    TextSpan(
                                      text: noAccountQuestion,
                                      style: GoogleFonts.outfit(
                                        color: DaiChainColors.mist,
                                        fontSize: 13,
                                      ),
                                      children: [
                                        TextSpan(
                                          text: createAccountLink,
                                          style: const TextStyle(
                                            color: DaiChainColors.goldSoft,
                                            fontWeight: FontWeight.bold,
                                          ),
                                        ),
                                      ],
                                    ),
                                  ),
                                ),
                              ),
                            ),
                        ],
                      ),
                      ),
                    ),
                    const SizedBox(height: 24),
                    const LegalFooter(),
                  ],
                ),
              ),
            ),
          ),
        ),
      ),
    );
  }
}

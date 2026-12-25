import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:go_router/go_router.dart';
import 'package:google_fonts/google_fonts.dart';

import '../../core/config/app_config.dart';
import '../../data/repositories/auth_repository.dart';
import '../../ui/components/glass_panel.dart';
import '../../ui/components/primary_button.dart';
import '../../ui/theme/daichain_theme.dart';
import '../legal/legal_footer.dart';
import 'auth_validators.dart';

class RegisterPage extends ConsumerStatefulWidget {
  const RegisterPage({super.key});

  @override
  ConsumerState<RegisterPage> createState() => _RegisterPageState();
}

class _RegisterPageState extends ConsumerState<RegisterPage> {
  final _formKey = GlobalKey<FormState>();
  final _nameController = TextEditingController();
  final _emailController = TextEditingController();
  final _passwordController = TextEditingController();
  final _confirmPasswordController = TextEditingController();
  final _walletAddressController = TextEditingController();
  bool _obscurePassword = true;
  bool _acceptedTerms = false;
  bool _termsError = false;

  @override
  void dispose() {
    _nameController.dispose();
    _emailController.dispose();
    _passwordController.dispose();
    _confirmPasswordController.dispose();
    _walletAddressController.dispose();
    super.dispose();
  }

  Future<void> _submit() async {
    if (!_formKey.currentState!.validate()) return;

    if (!_acceptedTerms) {
      setState(() => _termsError = true);
      return;
    }

    final success = await ref.read(authStateProvider.notifier).register(
          name: _nameController.text,
          email: _emailController.text,
          password: _passwordController.text,
          walletAddress: _walletAddressController.text.trim().isEmpty
              ? null
              : _walletAddressController.text.trim(),
        );

    if (success && mounted) {
      String? from;
      try {
        from = GoRouterState.of(context).uri.queryParameters['from'];
      } catch (_) {
        // Suporta testes de widgets isolados sem GoRouterState
      }
      if (from != null && from.isNotEmpty) {
        try {
          context.go(from);
        } catch (_) {}
      } else {
        try {
          context.go('/');
        } catch (_) {}
      }
    }
  }

  @override
  Widget build(BuildContext context) {
    final cfg = AppConfig.current;
    final authState = ref.watch(authStateProvider);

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
                constraints: const BoxConstraints(maxWidth: 480),
                child: Column(
                  mainAxisSize: MainAxisSize.min,
                  children: [
                    // Cabeçalho da Marca
                    Text(
                      cfg.appName,
                      style: GoogleFonts.spaceGrotesk(
                        fontSize: 28,
                        fontWeight: FontWeight.bold,
                        color: Colors.white,
                      ),
                    ),
                    Text(
                      '${cfg.productLine} — Registro de Conta',
                      style: GoogleFonts.outfit(
                        fontSize: 14,
                        color: DaiChainColors.mist,
                      ),
                    ),
                    const SizedBox(height: 24),

                    // Formulário de Cadastro em GlassPanel
                    GlassPanel(
                      padding: const EdgeInsets.all(28),
                      child: Form(
                        key: _formKey,
                        child: Column(
                          crossAxisAlignment: CrossAxisAlignment.stretch,
                          children: [
                            Text(
                              'Criar Nova Conta de Acesso',
                              style: GoogleFonts.spaceGrotesk(
                                fontSize: 20,
                                fontWeight: FontWeight.w600,
                                color: DaiChainColors.goldSoft,
                              ),
                            ),
                            const SizedBox(height: 6),
                            Text(
                              'Crie sua conta para gerenciar permissões e ordens no Orquestrador. A carteira Web3 on-chain permanece soberana e segregada.',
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

                            // Nome Completo
                            Text(
                              'Nome Completo',
                              style: GoogleFonts.outfit(
                                fontSize: 13,
                                fontWeight: FontWeight.w500,
                                color: DaiChainColors.mist,
                              ),
                            ),
                            const SizedBox(height: 6),
                            Semantics(
                              textField: true,
                              label: 'Nome completo do usuário',
                              child: TextFormField(
                                key: const Key('register_name_field'),
                                controller: _nameController,
                                textInputAction: TextInputAction.next,
                                validator: AuthValidators.validateName,
                                style: const TextStyle(color: Colors.white),
                                decoration: const InputDecoration(
                                  hintText: 'Seu Nome',
                                  prefixIcon: Icon(
                                    Icons.person_outline_rounded,
                                    color: DaiChainColors.mist,
                                    size: 20,
                                  ),
                                ),
                              ),
                            ),
                            const SizedBox(height: 16),

                            // E-mail
                            Text(
                              'E-mail',
                              style: GoogleFonts.outfit(
                                fontSize: 13,
                                fontWeight: FontWeight.w500,
                                color: DaiChainColors.mist,
                              ),
                            ),
                            const SizedBox(height: 6),
                            Semantics(
                              textField: true,
                              label: 'E-mail para registro',
                              child: TextFormField(
                                key: const Key('register_email_field'),
                                controller: _emailController,
                                keyboardType: TextInputType.emailAddress,
                                textInputAction: TextInputAction.next,
                                validator: AuthValidators.validateEmail,
                                style: const TextStyle(color: Colors.white),
                                decoration: const InputDecoration(
                                  hintText: 'seu.email@exemplo.com',
                                  prefixIcon: Icon(
                                    Icons.email_outlined,
                                    color: DaiChainColors.mist,
                                    size: 20,
                                  ),
                                ),
                              ),
                            ),
                            const SizedBox(height: 16),

                            // Senha
                            Text(
                              'Senha',
                              style: GoogleFonts.outfit(
                                fontSize: 13,
                                fontWeight: FontWeight.w500,
                                color: DaiChainColors.mist,
                              ),
                            ),
                            const SizedBox(height: 6),
                            Semantics(
                              textField: true,
                              label: 'Senha de cadastro',
                              child: TextFormField(
                                key: const Key('register_password_field'),
                                controller: _passwordController,
                                obscureText: _obscurePassword,
                                textInputAction: TextInputAction.next,
                                validator: AuthValidators.validatePassword,
                                style: const TextStyle(color: Colors.white),
                                decoration: InputDecoration(
                                  hintText: 'Mínimo de 6 caracteres',
                                  prefixIcon: const Icon(
                                    Icons.lock_outline_rounded,
                                    color: DaiChainColors.mist,
                                    size: 20,
                                  ),
                                  suffixIcon: IconButton(
                                    tooltip: _obscurePassword
                                        ? 'Mostrar senha em texto claro'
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
                            const SizedBox(height: 16),

                            // Confirmar Senha
                            Text(
                              'Confirmar Senha',
                              style: GoogleFonts.outfit(
                                fontSize: 13,
                                fontWeight: FontWeight.w500,
                                color: DaiChainColors.mist,
                              ),
                            ),
                            const SizedBox(height: 6),
                            Semantics(
                              textField: true,
                              label: 'Confirmação de senha',
                              child: TextFormField(
                                key: const Key('register_confirm_password_field'),
                                controller: _confirmPasswordController,
                                obscureText: _obscurePassword,
                                textInputAction: TextInputAction.next,
                                validator: (v) =>
                                    AuthValidators.validatePasswordConfirm(
                                      v,
                                      _passwordController.text,
                                    ),
                                style: const TextStyle(color: Colors.white),
                                decoration: const InputDecoration(
                                  hintText: 'Repita a senha',
                                  prefixIcon: Icon(
                                    Icons.lock_reset_rounded,
                                    color: DaiChainColors.mist,
                                    size: 20,
                                  ),
                                ),
                              ),
                            ),
                            const SizedBox(height: 16),

                            // Endereço de Carteira Opcional
                            Text(
                              'Endereço de Carteira DAI Chain (Opcional)',
                              style: GoogleFonts.outfit(
                                fontSize: 13,
                                fontWeight: FontWeight.w500,
                                color: DaiChainColors.mist,
                              ),
                            ),
                            const SizedBox(height: 6),
                            Semantics(
                              textField: true,
                              label: 'Endereço de Carteira EVM Opcional',
                              child: TextFormField(
                                key: const Key('register_wallet_address_field'),
                                controller: _walletAddressController,
                                textInputAction: TextInputAction.done,
                                onFieldSubmitted: (_) => _submit(),
                                style: const TextStyle(color: Colors.white),
                                decoration: const InputDecoration(
                                  hintText: '0x... (deixe em branco para gerar)',
                                  prefixIcon: Icon(
                                    Icons.account_balance_wallet_outlined,
                                    color: DaiChainColors.mist,
                                    size: 20,
                                  ),
                                ),
                              ),
                            ),
                            const SizedBox(height: 18),

                            // Checkbox de Aceite dos Termos Legais
                            Row(
                              crossAxisAlignment: CrossAxisAlignment.start,
                              children: [
                                SizedBox(
                                  width: 24,
                                  height: 24,
                                  child: Checkbox(
                                    key: const Key('register_terms_checkbox'),
                                    value: _acceptedTerms,
                                    activeColor: DaiChainColors.gold,
                                    checkColor: DaiChainColors.slate,
                                    side: BorderSide(
                                      color: _termsError
                                          ? DaiChainColors.danger
                                          : DaiChainColors.mist,
                                    ),
                                    onChanged: (val) {
                                      setState(() {
                                        _acceptedTerms = val ?? false;
                                        if (_acceptedTerms) _termsError = false;
                                      });
                                    },
                                  ),
                                ),
                                const SizedBox(width: 10),
                                Expanded(
                                  child: Text.rich(
                                    TextSpan(
                                      text: 'Li e concordo com os ',
                                      style: GoogleFonts.outfit(
                                        fontSize: 13,
                                        color: DaiChainColors.mist,
                                      ),
                                      children: [
                                        WidgetSpan(
                                          alignment: PlaceholderAlignment.middle,
                                          child: InkWell(
                                            onTap: () =>
                                                context.go('/legal/terms'),
                                            child: Text(
                                              'Termos de Uso',
                                              style: GoogleFonts.outfit(
                                                fontSize: 13,
                                                color: DaiChainColors.goldSoft,
                                                fontWeight: FontWeight.bold,
                                                decoration:
                                                    TextDecoration.underline,
                                              ),
                                            ),
                                          ),
                                        ),
                                        const TextSpan(text: ', '),
                                        WidgetSpan(
                                          alignment: PlaceholderAlignment.middle,
                                          child: InkWell(
                                            onTap: () =>
                                                context.go('/legal/privacy'),
                                            child: Text(
                                              'Política de Privacidade',
                                              style: GoogleFonts.outfit(
                                                fontSize: 13,
                                                color: DaiChainColors.goldSoft,
                                                fontWeight: FontWeight.bold,
                                                decoration:
                                                    TextDecoration.underline,
                                              ),
                                            ),
                                          ),
                                        ),
                                        const TextSpan(text: ' e '),
                                        WidgetSpan(
                                          alignment: PlaceholderAlignment.middle,
                                          child: InkWell(
                                            onTap: () =>
                                                context.go('/legal/risk'),
                                            child: Text(
                                              'Aviso de Riscos',
                                              style: GoogleFonts.outfit(
                                                fontSize: 13,
                                                color: DaiChainColors.goldSoft,
                                                fontWeight: FontWeight.bold,
                                                decoration:
                                                    TextDecoration.underline,
                                              ),
                                            ),
                                          ),
                                        ),
                                        const TextSpan(text: ' (v0).'),
                                      ],
                                    ),
                                  ),
                                ),
                              ],
                            ),
                            if (_termsError) ...[
                              const SizedBox(height: 6),
                              Text(
                                'Você deve aceitar os termos e avisos de risco para criar sua conta',
                                style: GoogleFonts.outfit(
                                  fontSize: 12,
                                  color: DaiChainColors.danger,
                                ),
                              ),
                            ],
                            const SizedBox(height: 24),

                            // Botão Registrar
                            PrimaryButton(
                              label: 'Concluir Cadastro',
                              semanticsLabel: 'Concluir Cadastro de Nova Conta',
                              loading: authState.isLoading,
                              onPressed: _submit,
                            ),
                            const SizedBox(height: 16),

                            // Alternar para Login
                            Center(
                              child: Semantics(
                                button: true,
                                label: 'Já possui conta? Entrar na sessão',
                                child: TextButton(
                                  onPressed: () {
                                    ref
                                        .read(authStateProvider.notifier)
                                        .clearError();
                                    context.go('/auth/login');
                                  },
                                  child: Text.rich(
                                  TextSpan(
                                    text: 'Já possui conta? ',
                                    style: GoogleFonts.outfit(
                                      color: DaiChainColors.mist,
                                      fontSize: 13,
                                    ),
                                    children: const [
                                      TextSpan(
                                        text: 'Entrar',
                                        style: TextStyle(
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

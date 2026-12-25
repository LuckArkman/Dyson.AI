import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:go_router/go_router.dart';
import 'package:google_fonts/google_fonts.dart';

import '../../core/storage/onboarding_store.dart';
import '../../data/repositories/auth_repository.dart';
import '../../ui/components/glass_panel.dart';
import '../../ui/components/primary_button.dart';
import '../../ui/theme/daichain_theme.dart';
import '../onboarding/onboarding_tour_dialog.dart';

class ProfilePage extends ConsumerStatefulWidget {
  const ProfilePage({super.key});

  @override
  ConsumerState<ProfilePage> createState() => _ProfilePageState();
}

class _ProfilePageState extends ConsumerState<ProfilePage> {
  final _formKey = GlobalKey<FormState>();
  late final TextEditingController _nameController;
  late final TextEditingController _userNameController;
  late final TextEditingController _nicknameController;

  bool _isEditing = false;
  bool _isSaving = false;

  @override
  void initState() {
    super.initState();
    _nameController = TextEditingController();
    _userNameController = TextEditingController();
    _nicknameController = TextEditingController();

    WidgetsBinding.instance.addPostFrameCallback((_) {
      ref.read(authStateProvider.notifier).fetchProfile();
    });
  }

  @override
  void dispose() {
    _nameController.dispose();
    _userNameController.dispose();
    _nicknameController.dispose();
    super.dispose();
  }

  void _startEditing(Map<String, dynamic> user) {
    setState(() {
      _nameController.text =
          (user['PersonalName'] ?? user['name'] ?? '').toString();
      _userNameController.text =
          (user['UserName'] ?? user['userName'] ?? '').toString();
      _nicknameController.text =
          (user['Nickname'] ?? user['nickname'] ?? '').toString();
      _isEditing = true;
    });
  }

  void _cancelEditing() {
    setState(() {
      _isEditing = false;
      _isSaving = false;
    });
  }

  Future<void> _saveProfile() async {
    if (!_formKey.currentState!.validate()) return;

    setState(() => _isSaving = true);

    final success = await ref.read(authStateProvider.notifier).updateProfile(
          personalName: _nameController.text,
          userName: _userNameController.text.trim().isEmpty
              ? null
              : _userNameController.text.trim(),
          nickname: _nicknameController.text.trim().isEmpty
              ? null
              : _nicknameController.text.trim(),
        );

    if (mounted) {
      setState(() {
        _isSaving = false;
        if (success) _isEditing = false;
      });

      ScaffoldMessenger.of(context).showSnackBar(
        SnackBar(
          content: Text(
            success
                ? 'Perfil atualizado com sucesso!'
                : 'Não foi possível salvar as alterações.',
          ),
          backgroundColor:
              success ? DaiChainColors.success : DaiChainColors.danger,
        ),
      );
    }
  }

  void _confirmLogout() {
    showDialog(
      context: context,
      builder: (ctx) => AlertDialog(
        backgroundColor: DaiChainColors.slateMid,
        shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(16)),
        title: Text(
          'Encerrar Sessão',
          style: GoogleFonts.spaceGrotesk(
            fontWeight: FontWeight.bold,
            color: Colors.white,
          ),
        ),
        content: Text(
          'Deseja realmente sair da sua conta de acesso? As chaves de sessão serão apagadas da memória.',
          style: GoogleFonts.outfit(color: DaiChainColors.mist),
        ),
        actions: [
          TextButton(
            onPressed: () => Navigator.of(ctx).pop(),
            child: const Text('Cancelar',
                style: TextStyle(color: DaiChainColors.mist)),
          ),
          FilledButton(
            style: FilledButton.styleFrom(
              backgroundColor: DaiChainColors.danger,
              foregroundColor: Colors.white,
            ),
            onPressed: () {
              Navigator.of(ctx).pop();
              ref.read(authStateProvider.notifier).logout();
              try {
                context.go('/auth/login');
              } catch (_) {
                // Suporta execução em testes de widgets isolados sem GoRouter
              }
            },
            child: const Text('Sair'),
          ),
        ],
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final authState = ref.watch(authStateProvider);
    final user = authState.user ?? {};

    final personalName =
        (user['PersonalName'] ?? user['name'] ?? 'Usuário').toString();
    final userName = (user['UserName'] ?? user['userName'] ?? '').toString();
    final nickname = (user['Nickname'] ?? user['nickname'] ?? '').toString();
    final email =
        (user['Email'] ?? user['email'] ?? 'Não informado').toString();
    final walletAddress =
        (user['WalletAddress'] ?? user['walletAddress'] ?? 'Não vinculada')
            .toString();
    final id = (user['Id'] ?? user['id'] ?? 'Sessão ativa').toString();

    return SingleChildScrollView(
      padding: const EdgeInsets.all(24),
      child: Center(
        child: ConstrainedBox(
          constraints: const BoxConstraints(maxWidth: 800),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              // Cabeçalho e botões de ação superior
              Row(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Expanded(
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        Text(
                          'Perfil da Conta',
                          style: GoogleFonts.spaceGrotesk(
                            fontSize: 32,
                            fontWeight: FontWeight.w700,
                            color: Colors.white,
                          ),
                        ),
                        const SizedBox(height: 8),
                        Text(
                          'Identidade cadastral e permissões de sessão sincronizadas via Orquestrador (/Session/me).',
                          style: GoogleFonts.outfit(
                            fontSize: 15,
                            color: DaiChainColors.mist,
                          ),
                        ),
                      ],
                    ),
                  ),
                  OutlinedButton.icon(
                    key: const Key('profile_restart_tour_button'),
                    style: OutlinedButton.styleFrom(
                      foregroundColor: DaiChainColors.goldSoft,
                      side: const BorderSide(color: DaiChainColors.glassBorder),
                      padding: const EdgeInsets.symmetric(
                        horizontal: 14,
                        vertical: 10,
                      ),
                    ),
                    onPressed: () {
                      ref.read(onboardingStateProvider.notifier).restartTour();
                      OnboardingTourDialog.show(context);
                    },
                    icon: const Icon(Icons.help_outline, size: 16),
                    label: const Text('Tour Guiado'),
                  ),
                ],
              ),
              const SizedBox(height: 24),

              if (_isEditing) ...[
                // Formulário de Edição de Perfil
                GlassPanel(
                  child: Form(
                    key: _formKey,
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        Row(
                          children: [
                            const Icon(Icons.edit,
                                color: DaiChainColors.gold, size: 22),
                            const SizedBox(width: 10),
                            Text(
                              'Editar Dados Cadastrais',
                              style: GoogleFonts.spaceGrotesk(
                                fontSize: 20,
                                fontWeight: FontWeight.bold,
                                color: Colors.white,
                              ),
                            ),
                          ],
                        ),
                        const SizedBox(height: 8),
                        Text(
                          'Atualize seu nome de exibição, username e apelido registrados no Orquestrador (PUT /Session/me).',
                          style: GoogleFonts.outfit(
                            fontSize: 13,
                            color: DaiChainColors.mist,
                          ),
                        ),
                        const Divider(
                            height: 28, color: DaiChainColors.glassBorder),

                        // Campo Nome Completo
                        Text(
                          'Nome Completo (PersonalName) *',
                          style: GoogleFonts.outfit(
                            fontSize: 13,
                            fontWeight: FontWeight.w500,
                            color: DaiChainColors.mist,
                          ),
                        ),
                        const SizedBox(height: 6),
                        TextFormField(
                          key: const Key('profile_personal_name_field'),
                          controller: _nameController,
                          style: const TextStyle(color: Colors.white),
                          validator: (value) {
                            if (value == null || value.trim().length < 2) {
                              return 'Informe um nome com ao menos 2 caracteres';
                            }
                            return null;
                          },
                          decoration: const InputDecoration(
                            hintText: 'Seu nome completo',
                            prefixIcon: Icon(Icons.person_outline, size: 20),
                          ),
                        ),
                        const SizedBox(height: 16),

                        // Campo Nome de Usuário (UserName)
                        Text(
                          'Nome de Usuário (UserName)',
                          style: GoogleFonts.outfit(
                            fontSize: 13,
                            fontWeight: FontWeight.w500,
                            color: DaiChainColors.mist,
                          ),
                        ),
                        const SizedBox(height: 6),
                        TextFormField(
                          key: const Key('profile_username_field'),
                          controller: _userNameController,
                          style: const TextStyle(color: Colors.white),
                          decoration: const InputDecoration(
                            hintText: 'ex: alice_web3',
                            prefixIcon:
                                Icon(Icons.alternate_email_rounded, size: 20),
                          ),
                        ),
                        const SizedBox(height: 16),

                        // Campo Apelido (Nickname)
                        Text(
                          'Apelido (Nickname)',
                          style: GoogleFonts.outfit(
                            fontSize: 13,
                            fontWeight: FontWeight.w500,
                            color: DaiChainColors.mist,
                          ),
                        ),
                        const SizedBox(height: 6),
                        TextFormField(
                          key: const Key('profile_nickname_field'),
                          controller: _nicknameController,
                          style: const TextStyle(color: Colors.white),
                          decoration: const InputDecoration(
                            hintText: 'ex: Alice',
                            prefixIcon: Icon(Icons.badge_outlined, size: 20),
                          ),
                        ),
                        const SizedBox(height: 20),

                        // Banner de Campos Imutáveis
                        Container(
                          padding: const EdgeInsets.all(12),
                          decoration: BoxDecoration(
                            color: DaiChainColors.slateMid.withValues(alpha: 0.6),
                            borderRadius: BorderRadius.circular(8),
                            border: Border.all(
                                color: DaiChainColors.glassBorder),
                          ),
                          child: Row(
                            children: [
                              const Icon(Icons.lock_outline,
                                  size: 18, color: DaiChainColors.goldSoft),
                              const SizedBox(width: 10),
                              Expanded(
                                child: Text(
                                  'E-mail institucional ($email) e carteira vinculada são imutáveis via perfil para preservar a integridade da identidade e custódia segregada.',
                                  style: GoogleFonts.outfit(
                                    fontSize: 12,
                                    color: DaiChainColors.mist,
                                  ),
                                ),
                              ),
                            ],
                          ),
                        ),
                        const SizedBox(height: 24),

                        // Botões de Ação do Form
                        Row(
                          children: [
                            PrimaryButton(
                              key: const Key('profile_save_button'),
                              label: 'Salvar Alterações',
                              expanded: false,
                              loading: _isSaving,
                              onPressed: _saveProfile,
                            ),
                            const SizedBox(width: 12),
                            TextButton(
                              key: const Key('profile_cancel_button'),
                              onPressed: _cancelEditing,
                              child: const Text('Cancelar',
                                  style:
                                      TextStyle(color: DaiChainColors.mist)),
                            ),
                          ],
                        ),
                      ],
                    ),
                  ),
                ),
              ] else ...[
                // Exibição Read-Only do Perfil
                GlassPanel(
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      Row(
                        children: [
                          CircleAvatar(
                            radius: 32,
                            backgroundColor: DaiChainColors.gold,
                            child: Text(
                              personalName.isNotEmpty
                                  ? personalName[0].toUpperCase()
                                  : 'U',
                              style: GoogleFonts.spaceGrotesk(
                                fontSize: 24,
                                fontWeight: FontWeight.bold,
                                color: DaiChainColors.slate,
                              ),
                            ),
                          ),
                          const SizedBox(width: 16),
                          Expanded(
                            child: Column(
                              crossAxisAlignment: CrossAxisAlignment.start,
                              children: [
                                Text(
                                  personalName,
                                  style: GoogleFonts.spaceGrotesk(
                                    fontSize: 22,
                                    fontWeight: FontWeight.w600,
                                    color: Colors.white,
                                  ),
                                ),
                                const SizedBox(height: 4),
                                Text(
                                  email,
                                  style: GoogleFonts.outfit(
                                    fontSize: 14,
                                    color: DaiChainColors.goldSoft,
                                  ),
                                ),
                              ],
                            ),
                          ),
                          FilledButton.icon(
                            key: const Key('profile_edit_button'),
                            style: FilledButton.styleFrom(
                              backgroundColor: DaiChainColors.gold,
                              foregroundColor: DaiChainColors.slate,
                              padding: const EdgeInsets.symmetric(
                                horizontal: 16,
                                vertical: 10,
                              ),
                            ),
                            onPressed: () => _startEditing(user),
                            icon: const Icon(Icons.edit, size: 16),
                            label: const Text('Editar Perfil',
                                style:
                                    TextStyle(fontWeight: FontWeight.bold)),
                          ),
                          const SizedBox(width: 8),
                          IconButton(
                            icon: const Icon(Icons.refresh,
                                color: DaiChainColors.mist),
                            tooltip: 'Atualizar dados',
                            onPressed: () => ref
                                .read(authStateProvider.notifier)
                                .fetchProfile(),
                          ),
                        ],
                      ),
                      const Divider(
                          height: 32, color: DaiChainColors.glassBorder),

                      _ProfileItem(
                        label: 'Nome de Exibição (PersonalName)',
                        value: personalName,
                        icon: Icons.person_outline,
                      ),
                      const SizedBox(height: 16),
                      _ProfileItem(
                        label: 'Nome de Usuário (UserName)',
                        value: userName.isEmpty ? 'Não definido' : '@$userName',
                        icon: Icons.alternate_email_rounded,
                      ),
                      const SizedBox(height: 16),
                      _ProfileItem(
                        label: 'Apelido (Nickname)',
                        value: nickname.isEmpty ? 'Não definido' : nickname,
                        icon: Icons.badge_outlined,
                      ),
                      const SizedBox(height: 16),
                      _ProfileItem(
                        label: 'ID da Conta (Orquestrador)',
                        value: id,
                        icon: Icons.fingerprint,
                      ),
                      const SizedBox(height: 16),
                      _ProfileItem(
                        label: 'Endereço de Carteira Vinculado',
                        value: walletAddress,
                        icon: Icons.account_balance_wallet_outlined,
                        isMonospace: true,
                      ),
                      const SizedBox(height: 16),
                      _ProfileItem(
                        label: 'Método de Custódia',
                        value:
                            'Segregada / Client-Custody (Zero Private Keys no Web)',
                        icon: Icons.security_rounded,
                      ),
                      const SizedBox(height: 32),
                      Row(
                        children: [
                          FilledButton.icon(
                            style: FilledButton.styleFrom(
                              backgroundColor: DaiChainColors.danger,
                              foregroundColor: Colors.white,
                              padding: const EdgeInsets.symmetric(
                                horizontal: 20,
                                vertical: 12,
                              ),
                            ),
                            onPressed: _confirmLogout,
                            icon: const Icon(Icons.logout, size: 18),
                            label: const Text('Encerrar Sessão'),
                          ),
                        ],
                      ),
                    ],
                  ),
                ),
              ],
            ],
          ),
        ),
      ),
    );
  }
}

class _ProfileItem extends StatelessWidget {
  const _ProfileItem({
    required this.label,
    required this.value,
    required this.icon,
    this.isMonospace = false,
  });

  final String label;
  final String value;
  final IconData icon;
  final bool isMonospace;

  @override
  Widget build(BuildContext context) {
    return Row(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        Icon(icon, size: 20, color: DaiChainColors.gold),
        const SizedBox(width: 12),
        Expanded(
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Text(
                label,
                style: GoogleFonts.outfit(
                  fontSize: 12,
                  fontWeight: FontWeight.w500,
                  color: DaiChainColors.mist,
                ),
              ),
              const SizedBox(height: 2),
              SelectableText(
                value,
                style: isMonospace
                    ? GoogleFonts.robotoMono(
                        fontSize: 14,
                        color: Colors.white,
                      )
                    : GoogleFonts.outfit(
                        fontSize: 15,
                        color: Colors.white,
                        fontWeight: FontWeight.w500,
                      ),
              ),
            ],
          ),
        ),
      ],
    );
  }
}

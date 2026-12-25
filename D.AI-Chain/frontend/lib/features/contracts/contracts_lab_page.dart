import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:go_router/go_router.dart';
import 'package:google_fonts/google_fonts.dart';

import '../../data/repositories/contracts_lab_repository.dart';
import '../../domain/contracts/contract_model.dart';
import '../../ui/components/glass_panel.dart';
import '../../ui/components/primary_button.dart';
import '../../ui/theme/daichain_theme.dart';

/// Página de Laboratório de Smart & AI Contracts (C09 • Sprint 33).
/// Ambiente experimental para inspeção, telemetria e simulação de contratos neurais.
class ContractsLabPage extends ConsumerWidget {
  const ContractsLabPage({super.key});

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final state = ref.watch(contractsLabProvider);
    final notifier = ref.read(contractsLabProvider.notifier);
    final selected = state.selectedContract;

    return Scaffold(
      backgroundColor: DaiChainColors.slate,
      body: Container(
        decoration: DaiChainTheme.atmosphere,
        child: SafeArea(
          child: Column(
            children: [
              // Cabeçalho da Página
              Padding(
                padding: const EdgeInsets.symmetric(horizontal: 24, vertical: 16),
                child: Row(
                  children: [
                    IconButton(
                      tooltip: 'Voltar',
                      icon: const Icon(Icons.arrow_back, color: DaiChainColors.mist),
                      onPressed: () {
                        if (context.canPop()) {
                          context.pop();
                        } else {
                          context.go('/wallet');
                        }
                      },
                    ),
                    const SizedBox(width: 8),
                    Expanded(
                      child: Column(
                        crossAxisAlignment: CrossAxisAlignment.start,
                        children: [
                          Row(
                            children: [
                              Text(
                                'AI Contracts Lab',
                                style: GoogleFonts.outfit(
                                  fontSize: 22,
                                  fontWeight: FontWeight.bold,
                                  color: DaiChainColors.mist,
                                ),
                              ),
                              const SizedBox(width: 10),
                              Container(
                                padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 3),
                                decoration: BoxDecoration(
                                  color: DaiChainColors.warning.withValues(alpha: 0.15),
                                  borderRadius: BorderRadius.circular(6),
                                  border: Border.all(
                                    color: DaiChainColors.warning.withValues(alpha: 0.4),
                                  ),
                                ),
                                child: Text(
                                  'EXPERIMENTAL L2',
                                  style: GoogleFonts.spaceGrotesk(
                                    fontSize: 11,
                                    fontWeight: FontWeight.bold,
                                    color: DaiChainColors.warning,
                                  ),
                                ),
                              ),
                            ],
                          ),
                          Text(
                            'Inspeção determinística, telemetria de ativação LSTM e simulação de inferência',
                            style: GoogleFonts.outfit(
                              fontSize: 13,
                              color: DaiChainColors.mist.withValues(alpha: 0.7),
                            ),
                          ),
                        ],
                      ),
                    ),
                    IconButton(
                      tooltip: 'Ir para Carteira',
                      icon: const Icon(Icons.account_balance_wallet_outlined, color: DaiChainColors.gold),
                      onPressed: () => context.go('/wallet'),
                    ),
                  ],
                ),
              ),

              Expanded(
                child: SingleChildScrollView(
                  padding: const EdgeInsets.symmetric(horizontal: 24, vertical: 8),
                  child: Center(
                    child: ConstrainedBox(
                      constraints: const BoxConstraints(maxWidth: 960),
                      child: Column(
                        crossAxisAlignment: CrossAxisAlignment.stretch,
                        children: [
                          // Banner de Warning Institucional do Laboratório
                          _buildWarningBanner(context),
                          const SizedBox(height: 20),

                          // Conteúdo Principal: Seletor de Contratos e Detalhes
                          LayoutBuilder(
                            builder: (context, constraints) {
                              final isWide = constraints.maxWidth >= 720;
                              if (isWide) {
                                return Row(
                                  crossAxisAlignment: CrossAxisAlignment.start,
                                  children: [
                                    Expanded(
                                      flex: 4,
                                      child: _buildContractsList(context, state, notifier),
                                    ),
                                    const SizedBox(width: 20),
                                    Expanded(
                                      flex: 6,
                                      child: _buildContractDetail(context, state, notifier, selected),
                                    ),
                                  ],
                                );
                              } else {
                                return Column(
                                  children: [
                                    _buildContractsList(context, state, notifier),
                                    const SizedBox(height: 20),
                                    _buildContractDetail(context, state, notifier, selected),
                                  ],
                                );
                              }
                            },
                          ),
                          const SizedBox(height: 32),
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
    );
  }

  /// Banner Institucional de Advertência do Laboratório (Warning Lab).
  Widget _buildWarningBanner(BuildContext context) {
    return Container(
      key: const Key('contracts_lab_warning_banner'),
      padding: const EdgeInsets.all(16),
      decoration: BoxDecoration(
        color: DaiChainColors.warning.withValues(alpha: 0.1),
        borderRadius: BorderRadius.circular(12),
        border: Border.all(
          color: DaiChainColors.warning.withValues(alpha: 0.35),
        ),
      ),
      child: Row(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          const Icon(
            Icons.science_outlined,
            color: DaiChainColors.warning,
            size: 26,
          ),
          const SizedBox(width: 14),
          Expanded(
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Text(
                  'Aviso de Ambiente Experimental',
                  style: GoogleFonts.outfit(
                    fontSize: 15,
                    fontWeight: FontWeight.bold,
                    color: DaiChainColors.warning,
                  ),
                ),
                const SizedBox(height: 4),
                Text(
                  'Este módulo é de acesso experimental para validação de modelos de inferência neural na Camada 2 (L2 PoA). Operações executadas aqui são de leitura e simulações determinísticas controladas.',
                  style: GoogleFonts.outfit(
                    fontSize: 13,
                    color: DaiChainColors.mist.withValues(alpha: 0.85),
                    height: 1.4,
                  ),
                ),
              ],
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildContractsList(
    BuildContext context,
    ContractsLabState state,
    ContractsLabNotifier notifier,
  ) {
    return GlassPanel(
      padding: const EdgeInsets.all(20),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Text(
            'Contratos Registrados',
            style: GoogleFonts.outfit(
              fontSize: 16,
              fontWeight: FontWeight.bold,
              color: DaiChainColors.gold,
            ),
          ),
          const SizedBox(height: 12),
          ...state.contracts.map((contract) {
            final isSelected = state.selectedContract?.contractAddress == contract.contractAddress;
            return Padding(
              padding: const EdgeInsets.only(bottom: 8),
              child: InkWell(
                key: Key('contract_item_${contract.contractName}'),
                onTap: () => notifier.selectContract(contract),
                borderRadius: BorderRadius.circular(10),
                child: Container(
                  padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 12),
                  decoration: BoxDecoration(
                    color: isSelected
                        ? DaiChainColors.deepTeal.withValues(alpha: 0.4)
                        : DaiChainColors.slate.withValues(alpha: 0.5),
                    borderRadius: BorderRadius.circular(10),
                    border: Border.all(
                      color: isSelected
                          ? DaiChainColors.gold
                          : Colors.white.withValues(alpha: 0.08),
                    ),
                  ),
                  child: Row(
                    children: [
                      Icon(
                        Icons.memory_rounded,
                        size: 20,
                        color: isSelected ? DaiChainColors.gold : DaiChainColors.mist,
                      ),
                      const SizedBox(width: 10),
                      Expanded(
                        child: Column(
                          crossAxisAlignment: CrossAxisAlignment.start,
                          children: [
                            Text(
                              contract.contractName,
                              style: GoogleFonts.outfit(
                                fontSize: 14,
                                fontWeight: isSelected ? FontWeight.bold : FontWeight.w500,
                                color: isSelected ? Colors.white : DaiChainColors.mist,
                              ),
                            ),
                            Text(
                              contract.shortAddress,
                              style: GoogleFonts.spaceGrotesk(
                                fontSize: 11,
                                color: DaiChainColors.mist.withValues(alpha: 0.6),
                              ),
                            ),
                          ],
                        ),
                      ),
                      if (isSelected)
                        const Icon(
                          Icons.arrow_forward_ios_rounded,
                          size: 14,
                          color: DaiChainColors.gold,
                        ),
                    ],
                  ),
                ),
              ),
            );
          }),
        ],
      ),
    );
  }

  Widget _buildContractDetail(
    BuildContext context,
    ContractsLabState state,
    ContractsLabNotifier notifier,
    AiContractSummary? contract,
  ) {
    if (contract == null) {
      return const SizedBox.shrink();
    }

    final debug = contract.debugInfo;

    return GlassPanel(
      padding: const EdgeInsets.all(24),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Row(
            children: [
              Expanded(
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Text(
                      contract.contractName,
                      key: const Key('selected_contract_name'),
                      style: GoogleFonts.outfit(
                        fontSize: 20,
                        fontWeight: FontWeight.bold,
                        color: DaiChainColors.mist,
                      ),
                    ),
                    const SizedBox(height: 4),
                    Text(
                      'Endereço: ${contract.contractAddress}',
                      style: GoogleFonts.spaceGrotesk(
                        fontSize: 12,
                        color: DaiChainColors.goldSoft,
                      ),
                    ),
                  ],
                ),
              ),
              IconButton(
                tooltip: 'Copiar Endereço',
                icon: const Icon(Icons.copy_rounded, size: 18, color: DaiChainColors.mist),
                onPressed: () {
                  Clipboard.setData(ClipboardData(text: contract.contractAddress));
                  ScaffoldMessenger.of(context).showSnackBar(
                    const SnackBar(content: Text('Endereço do contrato copiado!')),
                  );
                },
              ),
            ],
          ),
          const SizedBox(height: 16),
          const Divider(color: Colors.white12),
          const SizedBox(height: 16),

          // Metadados
          _buildInfoRow('Modelo Neural (URI)', contract.neuralModelUri),
          const SizedBox(height: 8),
          _buildInfoRow('Deployer', contract.deployerAddress),
          const SizedBox(height: 8),
          _buildInfoRow('Status do Módulo', contract.status.toUpperCase()),

          const SizedBox(height: 24),

          // Ações de Depuração e Simulação
          Wrap(
            spacing: 12,
            runSpacing: 12,
            children: [
              PrimaryButton(
                key: const Key('btn_debug_contract'),
                label: state.isDebugging ? 'Consultando...' : 'Obter Telemetria L2',
                icon: Icons.monitor_heart_outlined,
                onPressed: state.isDebugging
                    ? () {}
                    : () => notifier.fetchDebugInfo(contract.contractAddress),
              ),
              OutlinedButton.icon(
                key: const Key('btn_simulate_contract'),
                style: OutlinedButton.styleFrom(
                  foregroundColor: DaiChainColors.gold,
                  side: BorderSide(color: DaiChainColors.gold.withValues(alpha: 0.5)),
                  padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 12),
                  shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(10)),
                ),
                icon: const Icon(Icons.play_circle_outline_rounded, size: 18),
                label: Text(
                  state.isLoading ? 'Simulando...' : 'Simular Inferência',
                  style: GoogleFonts.outfit(fontWeight: FontWeight.bold),
                ),
                onPressed: state.isLoading
                    ? null
                    : () => notifier.simulateInference(
                          contractAddress: contract.contractAddress,
                          method: 'infer',
                        ),
              ),
            ],
          ),

          // Painel de Telemetria se carregado
          if (debug != null) ...[
            const SizedBox(height: 24),
            Container(
              padding: const EdgeInsets.all(16),
              decoration: BoxDecoration(
                color: DaiChainColors.slate.withValues(alpha: 0.6),
                borderRadius: BorderRadius.circular(10),
                border: Border.all(color: DaiChainColors.success.withValues(alpha: 0.3)),
              ),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Row(
                    children: [
                      const Icon(Icons.check_circle_outline, size: 18, color: DaiChainColors.success),
                      const SizedBox(width: 8),
                      Expanded(
                        child: Text(
                          'Telemetria do Motor L2 (${debug.health})',
                          style: GoogleFonts.outfit(
                            fontSize: 14,
                            fontWeight: FontWeight.bold,
                            color: DaiChainColors.success,
                          ),
                        ),
                      ),
                    ],
                  ),
                  const SizedBox(height: 10),
                  Text('Ativações LSTM nesta Época: ${debug.lstmActivationsThisEpoch}',
                      style: GoogleFonts.spaceGrotesk(fontSize: 12, color: DaiChainColors.mist)),
                  const SizedBox(height: 4),
                  Text('Divergence Flags: ${debug.divergenceFlags}',
                      style: GoogleFonts.spaceGrotesk(fontSize: 12, color: DaiChainColors.mist)),
                  const SizedBox(height: 4),
                  Text('State Hash: ${debug.shortStateHash}',
                      style: GoogleFonts.spaceGrotesk(fontSize: 12, color: DaiChainColors.goldSoft)),
                ],
              ),
            ),
          ],

          // Painel de Resultado da Simulação
          if (state.simulationResult != null) ...[
            const SizedBox(height: 16),
            Container(
              padding: const EdgeInsets.all(16),
              decoration: BoxDecoration(
                color: DaiChainColors.slate.withValues(alpha: 0.6),
                borderRadius: BorderRadius.circular(10),
                border: Border.all(color: DaiChainColors.gold.withValues(alpha: 0.3)),
              ),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Row(
                    children: [
                      const Icon(Icons.bolt_rounded, size: 18, color: DaiChainColors.gold),
                      const SizedBox(width: 8),
                      Text(
                        'Resultado da Simulação',
                        style: GoogleFonts.outfit(
                          fontSize: 14,
                          fontWeight: FontWeight.bold,
                          color: DaiChainColors.gold,
                        ),
                      ),
                    ],
                  ),
                  const SizedBox(height: 8),
                  Text(
                    'Mensagem: ${state.simulationResult!['message'] ?? 'OK'}',
                    style: GoogleFonts.outfit(fontSize: 13, color: DaiChainColors.mist),
                  ),
                  if (state.simulationResult!['transactionHash'] != null)
                    Text(
                      'Tx Hash: ${state.simulationResult!['transactionHash']}',
                      style: GoogleFonts.spaceGrotesk(fontSize: 11, color: DaiChainColors.mist.withValues(alpha: 0.7)),
                    ),
                ],
              ),
            ),
          ],

          // Mensagem de Erro ou Nó Offline
          if (state.errorMessage != null) ...[
            const SizedBox(height: 16),
            Container(
              padding: const EdgeInsets.all(12),
              decoration: BoxDecoration(
                color: DaiChainColors.danger.withValues(alpha: 0.1),
                borderRadius: BorderRadius.circular(8),
                border: Border.all(color: DaiChainColors.danger.withValues(alpha: 0.3)),
              ),
              child: Text(
                state.errorMessage!,
                style: GoogleFonts.outfit(fontSize: 12, color: DaiChainColors.danger),
              ),
            ),
          ],
        ],
      ),
    );
  }

  Widget _buildInfoRow(String label, String value) {
    return Row(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        SizedBox(
          width: 140,
          child: Text(
            label,
            style: GoogleFonts.outfit(
              fontSize: 12,
              color: DaiChainColors.mist.withValues(alpha: 0.6),
            ),
          ),
        ),
        Expanded(
          child: Text(
            value,
            style: GoogleFonts.spaceGrotesk(
              fontSize: 12,
              color: DaiChainColors.mist,
            ),
          ),
        ),
      ],
    );
  }
}

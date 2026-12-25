import 'dart:convert';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:google_fonts/google_fonts.dart';

import '../../data/repositories/network_repository.dart';
import '../../domain/network/network_graph.dart';
import '../../domain/network/network_health.dart';
import '../../domain/network/node_status.dart';
import '../../ui/components/glass_panel.dart';
import '../../ui/theme/daichain_theme.dart';

/// Página de Status da Rede e Topologia de Nós P2P (Sprint 18 • D02/D03).
class NetworkPage extends ConsumerStatefulWidget {
  const NetworkPage({super.key});

  @override
  ConsumerState<NetworkPage> createState() => _NetworkPageState();
}

class _NetworkPageState extends ConsumerState<NetworkPage> {
  final TextEditingController _searchController = TextEditingController();

  @override
  void dispose() {
    _searchController.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final state = ref.watch(networkStateProvider);
    final notifier = ref.read(networkStateProvider.notifier);

    return Scaffold(
      backgroundColor: Colors.transparent,
      body: Container(
        decoration: DaiChainTheme.atmosphere,
        child: SafeArea(
          child: LayoutBuilder(
            builder: (context, constraints) {
              final isDesktop = constraints.maxWidth >= 900;

              return SingleChildScrollView(
                padding: EdgeInsets.symmetric(
                  horizontal: isDesktop ? 32 : 16,
                  vertical: 24,
                ),
                child: Center(
                  child: ConstrainedBox(
                    constraints: const BoxConstraints(maxWidth: 1200),
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.stretch,
                      children: [
                        _buildHeader(context, state, notifier),
                        const SizedBox(height: 20),
                        _buildTabBar(state, notifier),
                        const SizedBox(height: 20),
                        if (state.isLoading)
                          const Center(
                            child: Padding(
                              padding: EdgeInsets.symmetric(vertical: 48),
                              child: CircularProgressIndicator(color: DaiChainColors.gold),
                            ),
                          )
                        else if (state.isOffline && !state.hasData)
                          _buildOfflineState(context, state, notifier)
                        else
                          switch (state.currentTab) {
                            NetworkTab.health => _buildHealthView(context, state),
                            NetworkTab.graph => _buildGraphView(context, state, notifier),
                            NetworkTab.peers => _buildPeersView(context, state),
                          },
                      ],
                    ),
                  ),
                ),
              );
            },
          ),
        ),
      ),
    );
  }

  Widget _buildHeader(
    BuildContext context,
    NetworkState state,
    NetworkNotifier notifier,
  ) {
    final isOnline = !state.isOffline;
    final isFallback = state.health?.isLabFallback ?? false;

    return Wrap(
      alignment: WrapAlignment.spaceBetween,
      crossAxisAlignment: WrapCrossAlignment.center,
      spacing: 12,
      runSpacing: 12,
      children: [
        Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Row(
              mainAxisSize: MainAxisSize.min,
              children: [
                const Icon(Icons.hub_rounded, color: DaiChainColors.gold, size: 28),
                const SizedBox(width: 10),
                Text(
                  'Saúde & Topologia da Rede',
                  style: GoogleFonts.outfit(
                    fontSize: 24,
                    fontWeight: FontWeight.bold,
                    color: Colors.white,
                  ),
                ),
              ],
            ),
            const SizedBox(height: 4),
            Text(
              '0xAE7 (DAI Chain) • Supervisão da grade de nós e topologia de conhecimento P2P',
              style: GoogleFonts.outfit(
                fontSize: 13,
                color: DaiChainColors.mist,
              ),
            ),
          ],
        ),
        Row(
          mainAxisSize: MainAxisSize.min,
          children: [
            Container(
              padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 5),
              decoration: BoxDecoration(
                color: (isOnline ? DaiChainColors.success : DaiChainColors.warning)
                    .withValues(alpha: 0.15),
                borderRadius: BorderRadius.circular(20),
                border: Border.all(
                  color: (isOnline ? DaiChainColors.success : DaiChainColors.warning)
                      .withValues(alpha: 0.35),
                ),
              ),
              child: Row(
                mainAxisSize: MainAxisSize.min,
                children: [
                  Container(
                    width: 8,
                    height: 8,
                    decoration: BoxDecoration(
                      shape: BoxShape.circle,
                      color: isOnline ? DaiChainColors.success : DaiChainColors.warning,
                    ),
                  ),
                  const SizedBox(width: 8),
                  Text(
                    isFallback
                        ? 'Modo Laboratório (Lab Mock)'
                        : (isOnline ? 'Rede Saudável' : 'Desconectado'),
                    style: GoogleFonts.outfit(
                      fontSize: 12,
                      fontWeight: FontWeight.bold,
                      color: Colors.white,
                    ),
                  ),
                ],
              ),
            ),
            const SizedBox(width: 10),
            IconButton(
              key: const ValueKey('network_refresh_button'),
              icon: const Icon(Icons.refresh_rounded, color: DaiChainColors.gold),
              tooltip: 'Atualizar métricas da rede',
              onPressed: () => notifier.refresh(),
            ),
          ],
        ),
      ],
    );
  }

  Widget _buildTabBar(NetworkState state, NetworkNotifier notifier) {
    return Container(
      padding: const EdgeInsets.all(4),
      decoration: BoxDecoration(
        color: DaiChainColors.slate.withValues(alpha: 0.5),
        borderRadius: BorderRadius.circular(12),
        border: Border.all(color: Colors.white.withValues(alpha: 0.08)),
      ),
      child: Row(
        mainAxisSize: MainAxisSize.min,
        children: [
          _buildTabItem(
            label: 'Saúde & Métricas (D02)',
            icon: Icons.monitor_heart_outlined,
            isSelected: state.currentTab == NetworkTab.health,
            onTap: () => notifier.setTab(NetworkTab.health),
            key: const ValueKey('tab_network_health'),
          ),
          _buildTabItem(
            label: 'Topologia / Grafo (D03)',
            icon: Icons.account_tree_outlined,
            isSelected: state.currentTab == NetworkTab.graph,
            onTap: () => notifier.setTab(NetworkTab.graph),
            key: const ValueKey('tab_network_graph'),
          ),
          _buildTabItem(
            label: 'Pares Gossip',
            icon: Icons.connect_without_contact_outlined,
            isSelected: state.currentTab == NetworkTab.peers,
            onTap: () => notifier.setTab(NetworkTab.peers),
            key: const ValueKey('tab_network_peers'),
          ),
        ],
      ),
    );
  }

  Widget _buildTabItem({
    required String label,
    required IconData icon,
    required bool isSelected,
    required VoidCallback onTap,
    required Key key,
  }) {
    return InkWell(
      key: key,
      onTap: onTap,
      borderRadius: BorderRadius.circular(8),
      child: Container(
        padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 8),
        decoration: BoxDecoration(
          color: isSelected ? DaiChainColors.gold.withValues(alpha: 0.2) : Colors.transparent,
          borderRadius: BorderRadius.circular(8),
          border: isSelected
              ? Border.all(color: DaiChainColors.gold.withValues(alpha: 0.4))
              : null,
        ),
        child: Row(
          mainAxisSize: MainAxisSize.min,
          children: [
            Icon(
              icon,
              size: 16,
              color: isSelected ? DaiChainColors.gold : DaiChainColors.mist,
            ),
            const SizedBox(width: 6),
            Text(
              label,
              style: GoogleFonts.outfit(
                fontSize: 13,
                fontWeight: isSelected ? FontWeight.bold : FontWeight.w500,
                color: isSelected ? Colors.white : DaiChainColors.mist,
              ),
            ),
          ],
        ),
      ),
    );
  }

  // ——— Visualização 1: Saúde & Métricas (D02) ———

  Widget _buildHealthView(BuildContext context, NetworkState state) {
    final health = state.health ?? NetworkHealth.labFallback();
    final status = state.nodeStatus ?? NodeStatus.labFallback();

    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        // Grid de 4 Cards Principais
        LayoutBuilder(
          builder: (context, constraints) {
            final isWide = constraints.maxWidth >= 700;
            return GridView.count(
              crossAxisCount: isWide ? 4 : 2,
              shrinkWrap: true,
              physics: const NeverScrollableScrollPhysics(),
              crossAxisSpacing: 12,
              mainAxisSpacing: 12,
              childAspectRatio: isWide ? 1.4 : 1.3,
              children: [
                _buildMetricCard(
                  key: const ValueKey('metric_online_nodes'),
                  title: 'Nós Online (Ativos)',
                  value: health.onlineNodes.toString(),
                  icon: Icons.dns_rounded,
                  color: DaiChainColors.success,
                  subtitle: 'Grade P2P Ativa',
                ),
                _buildMetricCard(
                  key: const ValueKey('metric_offline_nodes'),
                  title: 'Nós Offline',
                  value: health.offlineNodes.toString(),
                  icon: Icons.portable_wifi_off_rounded,
                  color: DaiChainColors.mist,
                  subtitle: 'Em espera / sync',
                ),
                _buildMetricCard(
                  key: const ValueKey('metric_knowledge_areas'),
                  title: 'Áreas de Conhecimento',
                  value: health.knowledgeAreasTotal.toString(),
                  icon: Icons.psychology_outlined,
                  color: DaiChainColors.gold,
                  subtitle: 'Ontologia Neo4j',
                ),
                _buildMetricCard(
                  key: const ValueKey('metric_specialized_areas'),
                  title: 'Áreas c/ Especialização',
                  value: health.specializedAreas.toString(),
                  icon: Icons.military_tech_outlined,
                  color: DaiChainColors.goldSoft,
                  subtitle: '${health.ourSpecializedNodes} nós treinados',
                ),
              ],
            );
          },
        ),
        const SizedBox(height: 20),
        // Qualidade P2P & Status Local
        Row(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Expanded(
              flex: 6,
              child: GlassPanel(
                key: const ValueKey('p2p_quality_panel'),
                padding: const EdgeInsets.all(20),
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Row(
                      children: [
                        const Icon(Icons.speed_rounded, color: DaiChainColors.gold, size: 20),
                        const SizedBox(width: 8),
                        Text(
                          'Métricas de Qualidade P2P',
                          style: GoogleFonts.outfit(
                            fontSize: 16,
                            fontWeight: FontWeight.bold,
                            color: Colors.white,
                          ),
                        ),
                      ],
                    ),
                    const SizedBox(height: 16),
                    GridView.count(
                      crossAxisCount: 2,
                      shrinkWrap: true,
                      physics: const NeverScrollableScrollPhysics(),
                      crossAxisSpacing: 12,
                      mainAxisSpacing: 12,
                      childAspectRatio: 2.2,
                      children: [
                        _buildQualityBox('LATÊNCIA MÉDIA GLOBAL', '${health.latencyMs} ms'),
                        _buildQualityBox('TAXA DE CHURN', '${health.churnRate}% / h'),
                        _buildQualityBox('ENTREGA DE PACOTES (PDR)', '${health.packetDeliveryPercent}%'),
                        _buildQualityBox('THROUGHPUT GLOBAL', health.globalThroughput),
                      ],
                    ),
                  ],
                ),
              ),
            ),
            const SizedBox(width: 20),
            Expanded(
              flex: 4,
              child: GlassPanel(
                key: const ValueKey('local_node_panel'),
                padding: const EdgeInsets.all(20),
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Row(
                      children: [
                        const Icon(Icons.computer_rounded, color: DaiChainColors.goldSoft, size: 20),
                        const SizedBox(width: 8),
                        Text(
                          'Nó Local & Consenso',
                          style: GoogleFonts.outfit(
                            fontSize: 16,
                            fontWeight: FontWeight.bold,
                            color: Colors.white,
                          ),
                        ),
                      ],
                    ),
                    const SizedBox(height: 16),
                    _buildInfoRow('ID do Nó:', status.truncatedId),
                    const Divider(height: 16, color: Colors.white10),
                    _buildInfoRow('Endereço P2P:', status.address),
                    const Divider(height: 16, color: Colors.white10),
                    _buildInfoRow('Peers Conectados:', status.peerCount.toString()),
                    const Divider(height: 16, color: Colors.white10),
                    _buildInfoRow('Consenso:', 'Galileu Akka.NET'),
                  ],
                ),
              ),
            ),
          ],
        ),
      ],
    );
  }

  Widget _buildMetricCard({
    required Key key,
    required String title,
    required String value,
    required IconData icon,
    required Color color,
    required String subtitle,
  }) {
    return GlassPanel(
      key: key,
      padding: const EdgeInsets.all(16),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        mainAxisAlignment: MainAxisAlignment.spaceBetween,
        children: [
          Row(
            mainAxisAlignment: MainAxisAlignment.spaceBetween,
            children: [
              Flexible(
                child: Text(
                  title,
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  style: GoogleFonts.outfit(
                    fontSize: 12,
                    fontWeight: FontWeight.w600,
                    color: DaiChainColors.mist,
                  ),
                ),
              ),
              Icon(icon, color: color, size: 18),
            ],
          ),
          Text(
            value,
            style: GoogleFonts.outfit(
              fontSize: 26,
              fontWeight: FontWeight.bold,
              color: Colors.white,
            ),
          ),
          Text(
            subtitle,
            style: GoogleFonts.outfit(
              fontSize: 11,
              color: color.withValues(alpha: 0.9),
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildQualityBox(String label, String value) {
    return Container(
      padding: const EdgeInsets.all(12),
      decoration: BoxDecoration(
        color: Colors.white.withValues(alpha: 0.03),
        borderRadius: BorderRadius.circular(10),
        border: Border.all(color: Colors.white.withValues(alpha: 0.06)),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        mainAxisAlignment: MainAxisAlignment.center,
        children: [
          Text(
            label,
            style: GoogleFonts.sourceCodePro(
              fontSize: 10,
              fontWeight: FontWeight.w600,
              color: DaiChainColors.mist,
            ),
          ),
          const SizedBox(height: 4),
          Text(
            value,
            style: GoogleFonts.outfit(
              fontSize: 16,
              fontWeight: FontWeight.bold,
              color: Colors.white,
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildInfoRow(String label, String value) {
    return Row(
      mainAxisAlignment: MainAxisAlignment.spaceBetween,
      children: [
        Text(
          label,
          style: GoogleFonts.outfit(fontSize: 12, color: DaiChainColors.mist),
        ),
        Text(
          value,
          style: GoogleFonts.sourceCodePro(
            fontSize: 12,
            fontWeight: FontWeight.w600,
            color: Colors.white,
          ),
        ),
      ],
    );
  }

  // ——— Visualização 2: Topologia / Grafo (D03) ———

  Widget _buildGraphView(
    BuildContext context,
    NetworkState state,
    NetworkNotifier notifier,
  ) {
    final graph = state.graph ?? NetworkGraphData.labFallback();
    final nodes = state.filteredNodes;
    final links = state.filteredLinks;

    final jsonString = const JsonEncoder.withIndent('  ').convert(graph.toJson());

    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        // Barra de Estatísticas & Filtro
        GlassPanel(
          key: const ValueKey('graph_stats_panel'),
          padding: const EdgeInsets.all(16),
          child: Wrap(
            alignment: WrapAlignment.spaceBetween,
            crossAxisAlignment: WrapCrossAlignment.center,
            spacing: 16,
            runSpacing: 12,
            children: [
              Row(
                mainAxisSize: MainAxisSize.min,
                children: [
                  _buildStatBadge('Total Nós', '${graph.totalNodes}'),
                  const SizedBox(width: 8),
                  _buildStatBadge('Nós AI', '${graph.aiNodesCount}', color: DaiChainColors.gold),
                  const SizedBox(width: 8),
                  _buildStatBadge('Skills', '${graph.skillsCount}', color: DaiChainColors.success),
                  const SizedBox(width: 8),
                  _buildStatBadge('Conexões', '${graph.totalLinks}', color: DaiChainColors.goldSoft),
                ],
              ),
              SizedBox(
                width: 260,
                child: TextField(
                  key: const ValueKey('graph_search_input'),
                  controller: _searchController,
                  onChanged: (v) => notifier.setSearchQuery(v),
                  style: GoogleFonts.outfit(color: Colors.white, fontSize: 13),
                  decoration: InputDecoration(
                    hintText: 'Filtrar nós ou skills...',
                    hintStyle: GoogleFonts.outfit(color: DaiChainColors.mist, fontSize: 13),
                    isDense: true,
                    contentPadding: const EdgeInsets.symmetric(horizontal: 12, vertical: 10),
                    prefixIcon: const Icon(Icons.search, size: 16, color: DaiChainColors.mist),
                    filled: true,
                    fillColor: Colors.white.withValues(alpha: 0.05),
                    border: OutlineInputBorder(
                      borderRadius: BorderRadius.circular(10),
                      borderSide: BorderSide(color: Colors.white.withValues(alpha: 0.1)),
                    ),
                  ),
                ),
              ),
            ],
          ),
        ),
        const SizedBox(height: 16),
        // Cards de Nós e Relacionamentos
        Row(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            // Lista de Nós
            Expanded(
              flex: 5,
              child: GlassPanel(
                key: const ValueKey('graph_nodes_panel'),
                padding: const EdgeInsets.all(18),
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Text(
                      'Nós da Topologia (${nodes.length})',
                      style: GoogleFonts.outfit(
                        fontSize: 15,
                        fontWeight: FontWeight.bold,
                        color: Colors.white,
                      ),
                    ),
                    const SizedBox(height: 12),
                    if (nodes.isEmpty)
                      Padding(
                        padding: const EdgeInsets.all(16),
                        child: Text(
                          'Nenhum nó encontrado para o filtro.',
                          style: GoogleFonts.outfit(color: DaiChainColors.mist, fontSize: 13),
                        ),
                      )
                    else
                      ListView.separated(
                        shrinkWrap: true,
                        physics: const NeverScrollableScrollPhysics(),
                        itemCount: nodes.length,
                        separatorBuilder: (context, index) => const Divider(height: 12, color: Colors.white10),
                        itemBuilder: (context, index) {
                          final n = nodes[index];
                          return Row(
                            children: [
                              Container(
                                padding: const EdgeInsets.all(6),
                                decoration: BoxDecoration(
                                  color: (n.isAiNode ? DaiChainColors.gold : DaiChainColors.success)
                                      .withValues(alpha: 0.15),
                                  shape: BoxShape.circle,
                                ),
                                child: Icon(
                                  n.isAiNode ? Icons.memory_rounded : Icons.psychology_rounded,
                                  size: 16,
                                  color: n.isAiNode ? DaiChainColors.gold : DaiChainColors.success,
                                ),
                              ),
                              const SizedBox(width: 10),
                              Expanded(
                                child: Column(
                                  crossAxisAlignment: CrossAxisAlignment.start,
                                  children: [
                                    Text(
                                      n.displayLabel,
                                      style: GoogleFonts.outfit(
                                        fontSize: 13,
                                        fontWeight: FontWeight.w600,
                                        color: Colors.white,
                                      ),
                                    ),
                                    Text(
                                      'Tipo: ${n.type} ${n.capacity > 0 ? "• Cap: ${n.capacity} MB" : ""}',
                                      style: GoogleFonts.sourceCodePro(
                                        fontSize: 11,
                                        color: DaiChainColors.mist,
                                      ),
                                    ),
                                  ],
                                ),
                              ),
                            ],
                          );
                        },
                      ),
                  ],
                ),
              ),
            ),
            const SizedBox(width: 16),
            // Conexões e Relações
            Expanded(
              flex: 5,
              child: GlassPanel(
                key: const ValueKey('graph_links_panel'),
                padding: const EdgeInsets.all(18),
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Text(
                      'Conexões / Arestas (${links.length})',
                      style: GoogleFonts.outfit(
                        fontSize: 15,
                        fontWeight: FontWeight.bold,
                        color: Colors.white,
                      ),
                    ),
                    const SizedBox(height: 12),
                    if (links.isEmpty)
                      Padding(
                        padding: const EdgeInsets.all(16),
                        child: Text(
                          'Nenhuma conexão encontrada para o filtro.',
                          style: GoogleFonts.outfit(color: DaiChainColors.mist, fontSize: 13),
                        ),
                      )
                    else
                      ListView.separated(
                        shrinkWrap: true,
                        physics: const NeverScrollableScrollPhysics(),
                        itemCount: links.length,
                        separatorBuilder: (context, index) => const Divider(height: 12, color: Colors.white10),
                        itemBuilder: (context, index) {
                          final l = links[index];
                          return Row(
                            children: [
                              const Icon(Icons.arrow_forward_rounded, size: 14, color: DaiChainColors.gold),
                              const SizedBox(width: 8),
                              Expanded(
                                child: Text(
                                  '${l.truncatedSource} ➔ ${l.target}',
                                  style: GoogleFonts.sourceCodePro(
                                    fontSize: 12,
                                    color: Colors.white,
                                  ),
                                ),
                              ),
                              Container(
                                padding: const EdgeInsets.symmetric(horizontal: 6, vertical: 2),
                                decoration: BoxDecoration(
                                  color: DaiChainColors.gold.withValues(alpha: 0.1),
                                  borderRadius: BorderRadius.circular(6),
                                ),
                                child: Text(
                                  '${(l.weight * 100).toInt()}%',
                                  style: GoogleFonts.outfit(
                                    fontSize: 11,
                                    fontWeight: FontWeight.bold,
                                    color: DaiChainColors.goldSoft,
                                  ),
                                ),
                              ),
                            ],
                          );
                        },
                      ),
                  ],
                ),
              ),
            ),
          ],
        ),
        const SizedBox(height: 16),
        // Visualizador Simples Graph JSON (D03)
        GlassPanel(
          key: const ValueKey('graph_json_viewer_panel'),
          padding: const EdgeInsets.all(18),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Row(
                mainAxisAlignment: MainAxisAlignment.spaceBetween,
                children: [
                  Row(
                    children: [
                      const Icon(Icons.code_rounded, color: DaiChainColors.gold, size: 18),
                      const SizedBox(width: 8),
                      Text(
                        'Visualização Simples Graph JSON (Read-only)',
                        style: GoogleFonts.outfit(
                          fontSize: 14,
                          fontWeight: FontWeight.bold,
                          color: Colors.white,
                        ),
                      ),
                    ],
                  ),
                  IconButton(
                    key: const ValueKey('copy_graph_json_button'),
                    icon: const Icon(Icons.copy_rounded, size: 16, color: DaiChainColors.mist),
                    tooltip: 'Copiar JSON do Grafo',
                    onPressed: () {
                      Clipboard.setData(ClipboardData(text: jsonString));
                      ScaffoldMessenger.of(context).showSnackBar(
                        const SnackBar(
                          content: Text('JSON do grafo copiado para a área de transferência!'),
                          duration: Duration(seconds: 2),
                        ),
                      );
                    },
                  ),
                ],
              ),
              const SizedBox(height: 8),
              Container(
                width: double.infinity,
                constraints: const BoxConstraints(maxHeight: 240),
                padding: const EdgeInsets.all(12),
                decoration: BoxDecoration(
                  color: Colors.black.withValues(alpha: 0.4),
                  borderRadius: BorderRadius.circular(8),
                  border: Border.all(color: Colors.white.withValues(alpha: 0.05)),
                ),
                child: SingleChildScrollView(
                  child: Text(
                    jsonString,
                    key: const ValueKey('graph_json_content_text'),
                    style: GoogleFonts.sourceCodePro(
                      fontSize: 11,
                      color: DaiChainColors.goldSoft,
                      height: 1.4,
                    ),
                  ),
                ),
              ),
            ],
          ),
        ),
      ],
    );
  }

  Widget _buildStatBadge(String label, String value, {Color color = Colors.white}) {
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 4),
      decoration: BoxDecoration(
        color: color.withValues(alpha: 0.1),
        borderRadius: BorderRadius.circular(8),
        border: Border.all(color: color.withValues(alpha: 0.2)),
      ),
      child: Text(
        '$label: $value',
        style: GoogleFonts.outfit(
          fontSize: 12,
          fontWeight: FontWeight.bold,
          color: color,
        ),
      ),
    );
  }

  // ——— Visualização 3: Pares Gossip ———

  Widget _buildPeersView(BuildContext context, NetworkState state) {
    final status = state.nodeStatus ?? NodeStatus.labFallback();
    final peers = status.knownPeers;

    return GlassPanel(
      key: const ValueKey('peers_list_panel'),
      padding: const EdgeInsets.all(20),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Row(
            mainAxisAlignment: MainAxisAlignment.spaceBetween,
            children: [
              Text(
                'Pares Conhecidos na Rede Gossip (${peers.length})',
                style: GoogleFonts.outfit(
                  fontSize: 16,
                  fontWeight: FontWeight.bold,
                  color: Colors.white,
                ),
              ),
              Text(
                'Protocolo: Gossip Protocol P2P',
                style: GoogleFonts.sourceCodePro(
                  fontSize: 12,
                  color: DaiChainColors.gold,
                ),
              ),
            ],
          ),
          const SizedBox(height: 16),
          if (peers.isEmpty)
            Padding(
              padding: const EdgeInsets.symmetric(vertical: 24),
              child: Center(
                child: Text(
                  'Nenhum par registrado no nó neste momento.',
                  style: GoogleFonts.outfit(color: DaiChainColors.mist),
                ),
              ),
            )
          else
            ListView.separated(
              shrinkWrap: true,
              physics: const NeverScrollableScrollPhysics(),
              itemCount: peers.length,
              separatorBuilder: (context, index) => const Divider(height: 16, color: Colors.white10),
              itemBuilder: (context, index) {
                final p = peers[index];
                return Row(
                  children: [
                    Container(
                      width: 8,
                      height: 8,
                      decoration: const BoxDecoration(
                        shape: BoxShape.circle,
                        color: DaiChainColors.success,
                      ),
                    ),
                    const SizedBox(width: 12),
                    Expanded(
                      child: Text(
                        p,
                        style: GoogleFonts.sourceCodePro(
                          fontSize: 13,
                          color: Colors.white,
                        ),
                      ),
                    ),
                    Container(
                      padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 2),
                      decoration: BoxDecoration(
                        color: DaiChainColors.success.withValues(alpha: 0.12),
                        borderRadius: BorderRadius.circular(6),
                      ),
                      child: Text(
                        'Conectado',
                        style: GoogleFonts.outfit(
                          fontSize: 11,
                          fontWeight: FontWeight.bold,
                          color: DaiChainColors.success,
                        ),
                      ),
                    ),
                  ],
                );
              },
            ),
        ],
      ),
    );
  }

  // ——— Estado Offline / Empty State ———

  Widget _buildOfflineState(
    BuildContext context,
    NetworkState state,
    NetworkNotifier notifier,
  ) {
    return Container(
      key: const ValueKey('network_offline_card'),
      padding: const EdgeInsets.all(32),
      decoration: BoxDecoration(
        color: DaiChainColors.slate.withValues(alpha: 0.4),
        borderRadius: BorderRadius.circular(16),
        border: Border.all(color: Colors.white.withValues(alpha: 0.08)),
      ),
      child: Column(
        mainAxisSize: MainAxisSize.min,
        children: [
          const Icon(
            Icons.wifi_off_rounded,
            color: DaiChainColors.warning,
            size: 48,
          ),
          const SizedBox(height: 16),
          Text(
            'Rede Indisponível ou Desconectada',
            style: GoogleFonts.outfit(
              fontSize: 18,
              fontWeight: FontWeight.bold,
              color: Colors.white,
            ),
          ),
          const SizedBox(height: 8),
          Text(
            state.errorMessage ??
                'Não foi possível obter métricas em tempo real do Orquestrador P2P (:5001).',
            textAlign: TextAlign.center,
            style: GoogleFonts.outfit(
              fontSize: 13,
              color: DaiChainColors.mist,
            ),
          ),
          const SizedBox(height: 24),
          Row(
            mainAxisAlignment: MainAxisAlignment.center,
            children: [
              OutlinedButton.icon(
                key: const ValueKey('retry_network_connection_button'),
                icon: const Icon(Icons.refresh_rounded, size: 16),
                label: const Text('Tentar Novamente'),
                style: OutlinedButton.styleFrom(
                  foregroundColor: DaiChainColors.gold,
                  side: const BorderSide(color: DaiChainColors.gold),
                ),
                onPressed: () => notifier.refresh(),
              ),
              const SizedBox(width: 12),
              ElevatedButton.icon(
                key: const ValueKey('load_lab_fallback_button'),
                icon: const Icon(Icons.science_outlined, size: 16),
                label: const Text('Carregar Dados de Laboratório (Mock)'),
                style: ElevatedButton.styleFrom(
                  backgroundColor: DaiChainColors.gold,
                  foregroundColor: DaiChainColors.slate,
                ),
                onPressed: () => notifier.setLabFallback(true),
              ),
            ],
          ),
        ],
      ),
    );
  }
}

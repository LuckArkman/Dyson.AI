import 'package:daichain_web/data/repositories/network_repository.dart';
import 'package:daichain_web/domain/network/network_graph.dart';
import 'package:daichain_web/domain/network/network_health.dart';
import 'package:daichain_web/domain/network/node_status.dart';
import 'package:daichain_web/features/network/network_page.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

class _FakeNetworkNotifier extends StateNotifier<NetworkState>
    implements NetworkNotifier {
  _FakeNetworkNotifier([super.initial = const NetworkState()]);

  int refreshCallCount = 0;

  @override
  Future<void> loadAll() async {}

  @override
  Future<void> refresh() async {
    refreshCallCount++;
  }

  @override
  void setLabFallback(bool enabled) {
    state = state.copyWith(
      useLabFallback: enabled,
      health: NetworkHealth.labFallback(),
      graph: NetworkGraphData.labFallback(),
      nodeStatus: NodeStatus.labFallback(),
      isOffline: false,
    );
  }

  @override
  void setSearchQuery(String query) {
    state = state.copyWith(searchQuery: query);
  }

  @override
  void setTab(NetworkTab tab) {
    state = state.copyWith(currentTab: tab);
  }
}

void main() {
  group('NetworkPage Widget Tests (Sprint 18 • D02/D03)', () {
    testWidgets('Renderiza visualização de Saúde & Métricas (D02) sem crash (AC Sprint 18)',
        (tester) async {
      tester.view.physicalSize = const Size(1280, 1000);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(() => tester.view.resetPhysicalSize());

      final fakeNotifier = _FakeNetworkNotifier(
        NetworkState(
          health: const NetworkHealth(
            totalNodes: 80,
            onlineNodes: 78,
            offlineNodes: 2,
            uptime: 99.98,
            latencyMs: 32,
            churnRate: 1.05,
            packetDeliveryPercent: 99.99,
            globalThroughput: '1.8 PB/s',
            knowledgeAreasTotal: 25,
            specializedAreas: 22,
            ourSpecializedNodes: 40,
          ),
          nodeStatus: const NodeStatus(
            id: 'node-alpha-1',
            address: '10.0.0.1:8472',
            peerCount: 4,
            knownPeers: ['10.0.0.2:8472', '10.0.0.3:8472'],
          ),
          currentTab: NetworkTab.health,
        ),
      );

      await tester.pumpWidget(
        ProviderScope(
          overrides: [
            networkStateProvider.overrideWith((ref) => fakeNotifier),
          ],
          child: const MaterialApp(
            home: NetworkPage(),
          ),
        ),
      );
      await tester.pumpAndSettle();

      // Verifica cabeçalho
      expect(find.text('Saúde & Topologia da Rede'), findsOneWidget);
      expect(find.text('Rede Saudável'), findsOneWidget);

      // Verifica 4 cards principais de métricas (D02)
      expect(find.byKey(const ValueKey('metric_online_nodes')), findsOneWidget);
      expect(find.text('78'), findsOneWidget);
      expect(find.byKey(const ValueKey('metric_offline_nodes')), findsOneWidget);
      expect(find.text('2'), findsOneWidget);
      expect(find.byKey(const ValueKey('metric_knowledge_areas')), findsOneWidget);
      expect(find.text('25'), findsOneWidget);
      expect(find.byKey(const ValueKey('metric_specialized_areas')), findsOneWidget);
      expect(find.text('22'), findsOneWidget);

      // Verifica painéis de qualidade P2P e nó local
      expect(find.byKey(const ValueKey('p2p_quality_panel')), findsOneWidget);
      expect(find.text('32 ms'), findsOneWidget);
      expect(find.text('1.05% / h'), findsOneWidget);
      expect(find.text('99.99%'), findsOneWidget);
      expect(find.text('1.8 PB/s'), findsOneWidget);

      expect(find.byKey(const ValueKey('local_node_panel')), findsOneWidget);
      expect(find.text('10.0.0.1:8472'), findsOneWidget);
    });

    testWidgets('Alterna para aba de Topologia / Grafo (D03), filtra e exibe JSON viewer',
        (tester) async {
      tester.view.physicalSize = const Size(1280, 1000);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(() => tester.view.resetPhysicalSize());

      final fakeNotifier = _FakeNetworkNotifier(
        const NetworkState(
          graph: NetworkGraphData(
            nodes: [
              NetworkNode(id: '0x1111111111111111111111111111111111111111', type: 'AiNode', label: 'Nó Especialista 1'),
              NetworkNode(id: 'Blockchain-Auditing', type: 'Skill', label: 'Auditoria Smart Contracts'),
            ],
            links: [
              NetworkLink(source: '0x1111111111111111111111111111111111111111', target: 'Blockchain-Auditing', weight: 0.99),
            ],
          ),
          currentTab: NetworkTab.graph,
        ),
      );

      await tester.pumpWidget(
        ProviderScope(
          overrides: [
            networkStateProvider.overrideWith((ref) => fakeNotifier),
          ],
          child: const MaterialApp(
            home: NetworkPage(),
          ),
        ),
      );
      await tester.pumpAndSettle();

      // Verifica painéis de grafo
      expect(find.byKey(const ValueKey('graph_stats_panel')), findsOneWidget);
      expect(find.byKey(const ValueKey('graph_nodes_panel')), findsOneWidget);
      expect(find.byKey(const ValueKey('graph_links_panel')), findsOneWidget);

      expect(find.text('Nó Especialista 1'), findsOneWidget);
      expect(find.text('Auditoria Smart Contracts'), findsOneWidget);

      // Verifica visualizador JSON (D03)
      expect(find.byKey(const ValueKey('graph_json_viewer_panel')), findsOneWidget);
      expect(find.byKey(const ValueKey('graph_json_content_text')), findsOneWidget);
      expect(find.byKey(const ValueKey('copy_graph_json_button')), findsOneWidget);

      // Clica no botão de cópia
      await tester.tap(find.byKey(const ValueKey('copy_graph_json_button')));
      await tester.pumpAndSettle();
      expect(find.text('JSON do grafo copiado para a área de transferência!'), findsOneWidget);
    });

    testWidgets('Exibe estado offline amigável quando API down e sem dados locais',
        (tester) async {
      tester.view.physicalSize = const Size(1280, 800);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(() => tester.view.resetPhysicalSize());

      final fakeNotifier = _FakeNetworkNotifier(
        const NetworkState(
          isOffline: true,
          errorMessage: 'Conexão recusada ao Orquestrador :5001',
        ),
      );

      await tester.pumpWidget(
        ProviderScope(
          overrides: [
            networkStateProvider.overrideWith((ref) => fakeNotifier),
          ],
          child: const MaterialApp(
            home: NetworkPage(),
          ),
        ),
      );
      await tester.pumpAndSettle();

      // Verifica card de estado offline
      expect(find.byKey(const ValueKey('network_offline_card')), findsOneWidget);
      expect(find.text('Rede Indisponível ou Desconectada'), findsOneWidget);
      expect(find.text('Conexão recusada ao Orquestrador :5001'), findsOneWidget);

      // Clica no botão para carregar dados de laboratório
      final loadLabButton = find.byKey(const ValueKey('load_lab_fallback_button'));
      expect(loadLabButton, findsOneWidget);
      await tester.tap(loadLabButton);
      await tester.pumpAndSettle();

      // Transiciona imediatamente para visualização sem crash
      expect(find.byKey(const ValueKey('network_offline_card')), findsNothing);
      expect(find.byKey(const ValueKey('metric_online_nodes')), findsOneWidget);
    });
  });
}

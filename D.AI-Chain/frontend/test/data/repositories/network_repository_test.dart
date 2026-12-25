import 'dart:convert';
import 'package:daichain_web/core/logging/app_logger.dart';
import 'package:daichain_web/data/network/orquestrador_api.dart';
import 'package:daichain_web/data/repositories/network_repository.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';

void main() {
  group('NetworkRepository Tests (Sprint 18 • D02/D03)', () {
    test('fetchHealth obtém métricas com sucesso via /api/node/health', () async {
      final mockClient = MockClient((request) async {
        expect(request.url.path, '/api/node/health');
        return http.Response(
          jsonEncode({
            'totalNodes': 100,
            'onlineNodes': 98,
            'offlineNodes': 2,
            'uptime': 99.99,
            'latency': 28,
            'churnRate': 0.9,
            'packetDelivery': 99.95,
            'globalThroughput': '3.2 PB/s',
            'knowledgeAreasTotal': 50,
            'specializedAreas': 45,
            'ourSpecializedNodes': 80,
          }),
          200,
          headers: {'content-type': 'application/json'},
        );
      });

      final api = OrquestradorApi(client: mockClient, logger: AppLogger(name: 'TestApi'));
      final repo = NetworkRepository(api: api, logger: AppLogger(name: 'TestRepo'));

      final health = await repo.fetchHealth();

      expect(health.totalNodes, 100);
      expect(health.onlineNodes, 98);
      expect(health.latencyMs, 28);
      expect(health.isLabFallback, isFalse);
    });

    test('fetchGraphData obtém nós e conexões com sucesso via /api/node/graph-data', () async {
      final mockClient = MockClient((request) async {
        expect(request.url.path, '/api/node/graph-data');
        return http.Response(
          jsonEncode({
            'nodes': [
              {'id': 'node-1', 'type': 'AiNode', 'capacity': 1000},
              {'id': 'skill-1', 'type': 'Skill'},
            ],
            'links': [
              {'source': 'node-1', 'target': 'skill-1', 'weight': 0.95},
            ],
          }),
          200,
          headers: {'content-type': 'application/json'},
        );
      });

      final api = OrquestradorApi(client: mockClient);
      final repo = NetworkRepository(api: api);

      final graph = await repo.fetchGraphData();

      expect(graph.nodes.length, 2);
      expect(graph.links.length, 1);
      expect(graph.aiNodesCount, 1);
      expect(graph.skillsCount, 1);
    });

    test('fetchNodeStatus obtém status local com sucesso via /api/node/status', () async {
      final mockClient = MockClient((request) async {
        expect(request.url.path, '/api/node/status');
        return http.Response(
          jsonEncode({
            'id': 'local-node-123',
            'address': '192.168.0.50:8472',
            'peerCount': 5,
            'knownPeers': ['peer-1:8472', 'peer-2:8472'],
          }),
          200,
          headers: {'content-type': 'application/json'},
        );
      });

      final api = OrquestradorApi(client: mockClient);
      final repo = NetworkRepository(api: api);

      final status = await repo.fetchNodeStatus();

      expect(status.id, 'local-node-123');
      expect(status.address, '192.168.0.50:8472');
      expect(status.peerCount, 5);
      expect(status.knownPeers.length, 2);
    });

    test('Retorna fallback lab amigável quando API falha e allowFallback é true', () async {
      final mockClient = MockClient((request) async {
        return http.Response('{"error": "Internal Error"}', 500);
      });

      final api = OrquestradorApi(client: mockClient);
      final repo = NetworkRepository(api: api);

      final health = await repo.fetchHealth(allowFallback: true);
      final graph = await repo.fetchGraphData(allowFallback: true);
      final status = await repo.fetchNodeStatus(allowFallback: true);

      expect(health.isLabFallback, isTrue);
      expect(graph.isLabFallback, isTrue);
      expect(status.isLabFallback, isTrue);
    });

    test('NetworkNotifier gerencia abas, busca e carregamento de estado', () async {
      final mockClient = MockClient((request) async {
        return http.Response(
          jsonEncode({
            'totalNodes': 10,
            'onlineNodes': 10,
            'offlineNodes': 0,
            'nodes': [
              {'id': 'alpha-node', 'type': 'AiNode'},
              {'id': 'beta-skill', 'type': 'Skill'},
            ],
            'links': [],
            'id': 'my-node',
            'address': '127.0.0.1:8472',
            'peerCount': 1,
            'knownPeers': ['peer-a:8472'],
          }),
          200,
          headers: {'content-type': 'application/json'},
        );
      });

      final api = OrquestradorApi(client: mockClient);
      final repo = NetworkRepository(api: api);
      final notifier = NetworkNotifier(repo, autoLoad: false);

      expect(notifier.state.isLoading, isFalse);
      expect(notifier.state.currentTab, NetworkTab.health);

      await notifier.loadAll();

      expect(notifier.state.health, isNotNull);
      expect(notifier.state.graph, isNotNull);
      expect(notifier.state.nodeStatus, isNotNull);

      // Alterna abas
      notifier.setTab(NetworkTab.graph);
      expect(notifier.state.currentTab, NetworkTab.graph);

      // Filtra nós
      notifier.setSearchQuery('alpha');
      expect(notifier.state.filteredNodes.length, 1);
      expect(notifier.state.filteredNodes.first.id, 'alpha-node');
    });
  });
}

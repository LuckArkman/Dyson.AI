import 'package:equatable/equatable.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../core/logging/app_logger.dart';
import '../../domain/network/network_graph.dart';
import '../../domain/network/network_health.dart';
import '../../domain/network/node_status.dart';
import '../network/orquestrador_api.dart';

/// Abas de navegação do painel de rede.
enum NetworkTab {
  health,
  graph,
  peers,
}

/// Estado do módulo de rede e topologia (Sprint 18 • D02/D03).
class NetworkState extends Equatable {
  const NetworkState({
    this.health,
    this.graph,
    this.nodeStatus,
    this.isLoading = false,
    this.isOffline = false,
    this.errorMessage,
    this.currentTab = NetworkTab.health,
    this.searchQuery = '',
    this.useLabFallback = true,
  });

  final NetworkHealth? health;
  final NetworkGraphData? graph;
  final NodeStatus? nodeStatus;
  final bool isLoading;
  final bool isOffline;
  final String? errorMessage;
  final NetworkTab currentTab;
  final String searchQuery;
  final bool useLabFallback;

  bool get hasData => health != null || graph != null || nodeStatus != null;

  List<NetworkNode> get filteredNodes {
    final g = graph;
    if (g == null) return const [];
    if (searchQuery.trim().isEmpty) return g.nodes;
    final q = searchQuery.toLowerCase().trim();
    return g.nodes.where((n) {
      return n.id.toLowerCase().contains(q) ||
          n.type.toLowerCase().contains(q) ||
          (n.label?.toLowerCase().contains(q) ?? false);
    }).toList();
  }

  List<NetworkLink> get filteredLinks {
    final g = graph;
    if (g == null) return const [];
    if (searchQuery.trim().isEmpty) return g.links;
    final q = searchQuery.toLowerCase().trim();
    return g.links.where((l) {
      return l.source.toLowerCase().contains(q) ||
          l.target.toLowerCase().contains(q) ||
          l.type.toLowerCase().contains(q);
    }).toList();
  }

  NetworkState copyWith({
    NetworkHealth? health,
    NetworkGraphData? graph,
    NodeStatus? nodeStatus,
    bool? isLoading,
    bool? isOffline,
    String? errorMessage,
    NetworkTab? currentTab,
    String? searchQuery,
    bool? useLabFallback,
    bool clearError = false,
  }) {
    return NetworkState(
      health: health ?? this.health,
      graph: graph ?? this.graph,
      nodeStatus: nodeStatus ?? this.nodeStatus,
      isLoading: isLoading ?? this.isLoading,
      isOffline: isOffline ?? this.isOffline,
      errorMessage: clearError ? null : (errorMessage ?? this.errorMessage),
      currentTab: currentTab ?? this.currentTab,
      searchQuery: searchQuery ?? this.searchQuery,
      useLabFallback: useLabFallback ?? this.useLabFallback,
    );
  }

  @override
  List<Object?> get props => [
        health,
        graph,
        nodeStatus,
        isLoading,
        isOffline,
        errorMessage,
        currentTab,
        searchQuery,
        useLabFallback,
      ];
}

/// Repositório de rede, nós e topologia de grafos.
class NetworkRepository {
  NetworkRepository({
    required this.api,
    AppLogger? logger,
  }) : _logger = logger ?? AppLogger(name: 'NetworkRepository');

  final OrquestradorApi api;
  final AppLogger _logger;

  Future<NetworkHealth> fetchHealth({bool allowFallback = true}) async {
    _logger.info('Buscando métricas de saúde da rede no Orquestrador...');
    try {
      final res = await api.getNodeHealth();
      return NetworkHealth.fromJson(res);
    } catch (e) {
      _logger.warning('Falha ao obter métricas de saúde ($e).');
      if (allowFallback) {
        _logger.info('Retornando fallback de laboratório para NetworkHealth.');
        return NetworkHealth.labFallback();
      }
      rethrow;
    }
  }

  Future<NetworkGraphData> fetchGraphData({bool allowFallback = true}) async {
    _logger.info('Buscando dados do grafo de nós no Orquestrador...');
    try {
      final res = await api.getNodeGraphData();
      return NetworkGraphData.fromJson(res);
    } catch (e) {
      _logger.warning('Falha ao obter dados do grafo ($e).');
      if (allowFallback) {
        _logger.info('Retornando fallback de laboratório para NetworkGraphData.');
        return NetworkGraphData.labFallback();
      }
      rethrow;
    }
  }

  Future<NodeStatus> fetchNodeStatus({bool allowFallback = true}) async {
    _logger.info('Buscando status do nó local no Orquestrador...');
    try {
      final res = await api.getNodeStatus();
      return NodeStatus.fromJson(res);
    } catch (e) {
      _logger.warning('Falha ao obter status do nó ($e).');
      if (allowFallback) {
        _logger.info('Retornando fallback de laboratório para NodeStatus.');
        return NodeStatus.labFallback();
      }
      rethrow;
    }
  }
}

/// Notifier que gerencia as informações de rede e topologia.
class NetworkNotifier extends StateNotifier<NetworkState> {
  NetworkNotifier(this._repository, {bool autoLoad = true})
      : super(const NetworkState()) {
    if (autoLoad) {
      loadAll();
    }
  }

  final NetworkRepository _repository;

  Future<void> loadAll() async {
    state = state.copyWith(isLoading: true, clearError: true);

    try {
      final results = await Future.wait([
        _repository.fetchHealth(allowFallback: state.useLabFallback),
        _repository.fetchGraphData(allowFallback: state.useLabFallback),
        _repository.fetchNodeStatus(allowFallback: state.useLabFallback),
      ]);

      state = state.copyWith(
        health: results[0] as NetworkHealth,
        graph: results[1] as NetworkGraphData,
        nodeStatus: results[2] as NodeStatus,
        isLoading: false,
        isOffline: false,
      );
    } catch (e) {
      state = state.copyWith(
        isLoading: false,
        isOffline: true,
        errorMessage: 'Não foi possível conectar ao nó da rede: $e',
      );
    }
  }

  Future<void> refresh() => loadAll();

  void setTab(NetworkTab tab) {
    state = state.copyWith(currentTab: tab);
  }

  void setSearchQuery(String query) {
    state = state.copyWith(searchQuery: query);
  }

  void setLabFallback(bool enabled) {
    state = state.copyWith(useLabFallback: enabled);
    loadAll();
  }
}

// Provedores Riverpod

final networkRepositoryProvider = Provider<NetworkRepository>((ref) {
  final api = ref.watch(orquestradorApiProvider);
  return NetworkRepository(api: api);
});

final networkStateProvider =
    StateNotifierProvider<NetworkNotifier, NetworkState>((ref) {
  final repo = ref.watch(networkRepositoryProvider);
  return NetworkNotifier(repo);
});

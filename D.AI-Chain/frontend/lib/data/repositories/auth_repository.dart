import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../core/errors/app_exception.dart';
import '../../core/logging/app_logger.dart';
import '../../core/storage/session_token_store.dart';
import '../../domain/auth/auth_state.dart';
import '../network/orquestrador_api.dart';

class AuthRepository {
  AuthRepository({
    OrquestradorApi? api,
    SessionTokenStore? tokenStore,
    AppLogger? logger,
  })  : _api = api ?? OrquestradorApi(),
        _tokenStore = tokenStore ?? SessionTokenStore(),
        _logger = logger ?? AppLogger(name: 'AuthRepository');

  final OrquestradorApi _api;
  final SessionTokenStore _tokenStore;
  final AppLogger _logger;

  SessionTokenStore get tokenStore => _tokenStore;

  Future<AuthState> login({
    required String email,
    required String password,
  }) async {
    _logger.info('Iniciando autenticação para $email');

    try {
      final response = await _api.login(email: email.trim(), password: password);

      String? token;
      if (response is String) {
        token = response;
      } else if (response is Map && response['token'] is String) {
        token = response['token'] as String;
      }

      if (token == null || token.isEmpty) {
        _logger.warning('Credenciais inválidas para $email');
        throw ApiException(
          'Credenciais inválidas. Verifique seu e-mail e senha.',
          code: 'unauthorized',
          statusCode: 401,
        );
      }

      _tokenStore.setToken(token);
      _api.setToken(token);

      Map<String, dynamic> user = {'email': email.trim()};
      if (response is Map) {
        if (response['walletAddress'] != null) user['walletAddress'] = response['walletAddress'];
        if (response['WalletAddress'] != null) user['WalletAddress'] = response['WalletAddress'];
        if (response['personalName'] != null) user['personalName'] = response['personalName'];
        if (response['PersonalName'] != null) user['PersonalName'] = response['PersonalName'];
      }
      try {
        final me = await _api.me();
        if (me.isNotEmpty) {
          user.addAll(me);
        }
      } catch (e) {
        _logger.info('Não foi possível obter dados adicionais do perfil: $e');
      }

      _logger.info('Usuário $email autenticado com sucesso');
      return AuthState(
        status: AuthStatus.authenticated,
        token: token,
        user: user,
      );
    } on ApiException catch (e) {
      _logger.warning('Falha na autenticação: ${e.message}');
      rethrow;
    } catch (e) {
      _logger.error('Erro inesperado no login', e);
      throw ApiException(
        'Falha de conexão com o Orquestrador. Tente novamente mais tarde.',
        code: 'connection_error',
      );
    }
  }

  Future<Map<String, dynamic>> register({
    required String name,
    required String email,
    required String password,
    String? walletAddress,
  }) async {
    _logger.info('Iniciando registro de conta para $email');

    try {
      final res = await _api.register(
        name: name.trim(),
        email: email.trim(),
        password: password,
        walletAddress: walletAddress?.trim(),
      );
      _logger.info('Conta criada com sucesso para $email');
      return res;
    } on ApiException catch (e) {
      if (e.statusCode == 409) {
        throw ApiException(
          'O e-mail informado já está cadastrado no sistema.',
          code: 'email_conflict',
          statusCode: 409,
        );
      }
      rethrow;
    } catch (e) {
      _logger.error('Erro inesperado no cadastro', e);
      throw ApiException(
        'Não foi possível registrar a conta no momento. Tente novamente.',
        code: 'register_error',
      );
    }
  }

  Future<Map<String, dynamic>> getMe() async {
    _logger.info('Buscando dados da sessão atual (/Session/me)');
    try {
      final res = await _api.me();
      return res;
    } on ApiException catch (e) {
      if (e.isUnauthorized) {
        _logger.warning('Token expirado ou inválido (401) no /Session/me');
        logout();
      }
      rethrow;
    }
  }

  Future<Map<String, dynamic>> updateProfile({
    required String personalName,
    String? userName,
    String? nickname,
  }) async {
    _logger.info('Atualizando dados de perfil no Orquestrador');
    try {
      final res = await _api.updateMe(
        personalName: personalName,
        userName: userName,
        nickname: nickname,
      );
      return res;
    } on ApiException catch (e) {
      if (e.isUnauthorized) {
        logout();
      }
      rethrow;
    } catch (e) {
      _logger.error('Erro inesperado ao atualizar perfil', e);
      throw ApiException(
        'Falha ao atualizar perfil. Tente novamente mais tarde.',
        code: 'update_profile_error',
      );
    }
  }

  void logout() {
    _tokenStore.clear();
    _api.setToken(null);
    _logger.info('Sessão encerrada pelo usuário');
  }
}

class AuthNotifier extends StateNotifier<AuthState> {
  AuthNotifier(this._repository) : super(const AuthState());

  final AuthRepository _repository;

  Future<bool> fetchProfile() async {
    if (!state.isAuthenticated) return false;

    try {
      final user = await _repository.getMe();
      state = state.copyWith(user: user);
      return true;
    } on ApiException catch (e) {
      if (e.isUnauthorized) {
        state = const AuthState(
          status: AuthStatus.unauthenticated,
          errorMessage: 'Sessão expirada. Faça login novamente.',
        );
      }
      return false;
    } catch (_) {
      return false;
    }
  }

  Future<bool> updateProfile({
    required String personalName,
    String? userName,
    String? nickname,
  }) async {
    if (!state.isAuthenticated) return false;

    try {
      await _repository.updateProfile(
        personalName: personalName,
        userName: userName,
        nickname: nickname,
      );

      final updatedUser = Map<String, dynamic>.from(state.user ?? {});
      updatedUser['PersonalName'] = personalName.trim();
      updatedUser['name'] = personalName.trim();
      if (userName != null) updatedUser['UserName'] = userName.trim();
      if (nickname != null) updatedUser['Nickname'] = nickname.trim();
      state = state.copyWith(user: updatedUser);

      // Re-sincroniza com /Session/me para consistência total com backend
      await fetchProfile();
      return true;
    } on ApiException catch (e) {
      if (e.isUnauthorized) {
        state = const AuthState(
          status: AuthStatus.unauthenticated,
          errorMessage: 'Sessão expirada. Faça login novamente.',
        );
      }
      return false;
    } catch (_) {
      return false;
    }
  }

  Future<bool> login(String email, String password) async {
    state = state.copyWith(status: AuthStatus.authenticating, errorMessage: null);

    try {
      final newState = await _repository.login(email: email, password: password);
      state = newState;
      return true;
    } on ApiException catch (e) {
      state = state.copyWith(
        status: AuthStatus.error,
        errorMessage: e.message,
      );
      return false;
    } catch (e) {
      state = state.copyWith(
        status: AuthStatus.error,
        errorMessage: 'Erro inesperado ao realizar login',
      );
      return false;
    }
  }

  Future<bool> register({
    required String name,
    required String email,
    required String password,
    String? walletAddress,
  }) async {
    state = state.copyWith(status: AuthStatus.authenticating, errorMessage: null);

    try {
      final regRes = await _repository.register(
        name: name,
        email: email,
        password: password,
        walletAddress: walletAddress,
      );
      // Realiza o login automaticamente após registro bem sucedido
      final loginState = await _repository.login(email: email, password: password);
      final userMap = Map<String, dynamic>.from(loginState.user ?? {});
      final returnedAddress = regRes['walletAddress'] ?? regRes['WalletAddress'];
      if (returnedAddress != null && (userMap['walletAddress'] == null || userMap['walletAddress'].toString().isEmpty)) {
        userMap['walletAddress'] = returnedAddress;
        userMap['WalletAddress'] = returnedAddress;
      }
      state = loginState.copyWith(user: userMap);
      return true;
    } on ApiException catch (e) {
      state = state.copyWith(
        status: AuthStatus.error,
        errorMessage: e.message,
      );
      return false;
    } catch (e) {
      state = state.copyWith(
        status: AuthStatus.error,
        errorMessage: 'Erro inesperado ao registrar a conta',
      );
      return false;
    }
  }

  void logout() {
    _repository.logout();
    state = const AuthState(status: AuthStatus.unauthenticated);
  }

  void clearError() {
    if (state.hasError) {
      state = state.copyWith(errorMessage: null, status: AuthStatus.unauthenticated);
    }
  }
}

final sessionTokenStoreProvider = Provider<SessionTokenStore>((ref) {
  return SessionTokenStore();
});

final authRepositoryProvider = Provider<AuthRepository>((ref) {
  final api = ref.watch(orquestradorApiProvider);
  final store = ref.watch(sessionTokenStoreProvider);
  return AuthRepository(api: api, tokenStore: store);
});

final authStateProvider = StateNotifierProvider<AuthNotifier, AuthState>((ref) {
  final repo = ref.watch(authRepositoryProvider);
  return AuthNotifier(repo);
});

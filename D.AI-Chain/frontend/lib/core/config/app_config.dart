/// Configuração de ambiente centralizada com suporte a `--dart-define`.
class AppConfig {
  const AppConfig({
    this.appName = const String.fromEnvironment('APP_NAME', defaultValue: 'Aethom'),
    this.productLine = const String.fromEnvironment('PRODUCT_LINE', defaultValue: 'DAI Chain'),
    this.orquestradorUrl = const String.fromEnvironment(
      'ORCHESTRATOR_URL',
      defaultValue: 'http://localhost:5001/api',
    ),
    this.daichainRpcUrl = const String.fromEnvironment(
      'DAICHAIN_RPC_URL',
      defaultValue: 'http://localhost:5097',
    ),
    this.canonicalChainId = const String.fromEnvironment(
      'CHAIN_ID',
      defaultValue: '0xAE7',
    ),
    this.logLevel = const String.fromEnvironment(
      'LOG_LEVEL',
      defaultValue: 'debug',
    ),
  });

  final String appName;
  final String productLine;
  final String orquestradorUrl;
  final String daichainRpcUrl;
  final String canonicalChainId;
  final String logLevel;

  /// Retorna o valor numérico decimal do Chain ID canônico (ex.: 0xAE7 -> 2791).
  int get canonicalChainIdDecimal {
    return parseChainId(canonicalChainId);
  }

  /// Converte qualquer representação hex (0xAE7, 0xae7) ou decimal ("2791") para int.
  static int parseChainId(dynamic value) {
    if (value is int) return value;
    final str = value.toString().trim();
    if (str.toLowerCase().startsWith('0x')) {
      return int.parse(str.substring(2), radix: 16);
    }
    return int.parse(str);
  }

  /// Converte para representação hexadecimal padronizada com prefixo '0x' em minúsculas ou maiúsculas.
  static String formatChainIdHex(int id) {
    return '0x${id.toRadixString(16).toUpperCase()}';
  }

  static AppConfig _current = const AppConfig();

  static AppConfig get current => _current;

  /// Permite sobrescrever a configuração para testes unitários ou de integração.
  static void setForTesting(AppConfig config) {
    _current = config;
  }

  /// Restaura a configuração padrão.
  static void reset() {
    _current = const AppConfig();
  }
}

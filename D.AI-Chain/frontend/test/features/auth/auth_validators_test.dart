import 'package:daichain_web/features/auth/auth_validators.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  group('AuthValidators Tests', () {
    test('Validação de nome completo', () {
      expect(AuthValidators.validateName(null), isNotNull);
      expect(AuthValidators.validateName(''), isNotNull);
      expect(AuthValidators.validateName('A'), isNotNull);
      expect(AuthValidators.validateName('Al'), isNull);
      expect(AuthValidators.validateName('Alice Smith'), isNull);
    });

    test('Validação de e-mail', () {
      expect(AuthValidators.validateEmail(null), isNotNull);
      expect(AuthValidators.validateEmail(''), isNotNull);
      expect(AuthValidators.validateEmail('invalido'), isNotNull);
      expect(AuthValidators.validateEmail('sem_arroba.com'), isNotNull);
      expect(AuthValidators.validateEmail('email@semdominio'), isNotNull);
      expect(AuthValidators.validateEmail('alice@example.com'), isNull);
      expect(AuthValidators.validateEmail('user.name+tag@sub.domain.org'), isNull);
    });

    test('Validação de senha', () {
      expect(AuthValidators.validatePassword(null), isNotNull);
      expect(AuthValidators.validatePassword(''), isNotNull);
      expect(AuthValidators.validatePassword('12345'), isNotNull);
      expect(AuthValidators.validatePassword('123456'), isNull);
      expect(AuthValidators.validatePassword('super_senha_forte_!@#'), isNull);
    });

    test('Validação de confirmação de senha', () {
      expect(AuthValidators.validatePasswordConfirm(null, 'senha123'), isNotNull);
      expect(AuthValidators.validatePasswordConfirm('', 'senha123'), isNotNull);
      expect(AuthValidators.validatePasswordConfirm('outra_senha', 'senha123'), isNotNull);
      expect(AuthValidators.validatePasswordConfirm('senha123', 'senha123'), isNull);
    });
  });
}

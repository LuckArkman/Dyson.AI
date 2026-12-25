import { authRepository } from '../repositories/AuthRepository';

export class AuthService {
  private tokenKey = 'dyson_auth_token';

  /**
   * Executa a lógica de negócio do login e salva o token
   */
  async login(identity: string, passphrase: string): Promise<void> {
    try {
      const data = await authRepository.login(identity, passphrase);
      if (data && data.token) {
        this.saveToken(data.token);
      } else {
        throw new Error("Credenciais inválidas ou erro no servidor.");
      }
    } catch (err) {
      console.error("AuthService: Erro no login:", err);
      throw err;
    }
  }

  /**
   * Executa o registro e automaticamente efetua login caso sucesso
   */
  async register(identity: string, passphrase: string): Promise<void> {
    try {
      await authRepository.register(identity, passphrase, { gpu: true, memory: '16GB' });
      await this.login(identity, passphrase);
    } catch (err) {
      console.error("AuthService: Erro no registro:", err);
      throw err;
    }
  }

  logout(): void {
    localStorage.removeItem(this.tokenKey);
    window.dispatchEvent(new Event('auth-unauthorized'));
  }

  getToken(): string | null {
    return localStorage.getItem(this.tokenKey);
  }

  saveToken(token: string): void {
    localStorage.setItem(this.tokenKey, token);
  }

  isAuthenticated(): boolean {
    return !!this.getToken();
  }
}

export const authService = new AuthService();

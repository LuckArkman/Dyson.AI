const BASE_URL = import.meta.env.VITE_API_URL || 'http://localhost:5001/api';

const normalizeIdentity = (identity: string) => {
  return identity.includes('@') ? identity : `${identity.replace(/\s+/g, '')}@dyson.ai`;
};

export class AuthRepository {
  /**
   * Realiza a chamada HTTP para autenticação (Login)
   */
  async login(identity: string, passphrase: string): Promise<{ token: string } | null> {
    const response = await fetch(`${BASE_URL}/session/login`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
      },
      // O C# (LoginRequest) espera Email e Password
      body: JSON.stringify({ email: normalizeIdentity(identity), password: passphrase })
    });

    if (!response.ok) {
      const errorData = await response.json().catch(() => ({}));
      throw new Error(errorData.message || `Login failed with status: ${response.status}`);
    }

    const text = await response.text();
    return text ? JSON.parse(text) : null;
  }

  /**
   * Realiza a chamada HTTP para registrar um novo nó (Register)
   */
  async register(identity: string, passphrase: string, hardwareContext: any = {}): Promise<void> {
    const response = await fetch(`${BASE_URL}/session/register`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
      },
      // O C# (RegisterRequest) espera Name, Email, Password
      body: JSON.stringify({ 
        name: identity, 
        email: normalizeIdentity(identity), 
        password: passphrase
      })
    });

    if (!response.ok) {
      const errorData = await response.json().catch(() => ({}));
      throw new Error(errorData.message || `Registration failed with status: ${response.status}`);
    }
  }
}

export const authRepository = new AuthRepository();

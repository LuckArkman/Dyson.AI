// API Client para comunicação com o Orquestrador

const BASE_URL = import.meta.env.VITE_API_URL || 'http://localhost:5001/api';

class ApiClient {
  private async fetchWithAuth(endpoint: string, options: RequestInit = {}) {
    const token = localStorage.getItem('dyson_auth_token');
    
    const headers: Record<string, string> = {
      'Content-Type': 'application/json',
      ...((options.headers as Record<string, string>) || {}),
    };

    if (token) {
      headers['Authorization'] = `Bearer ${token}`;
    }

    try {
      const response = await fetch(`${BASE_URL}${endpoint}`, {
        ...options,
        headers,
      });

      if (!response.ok) {
        // Tratar erros 401/403 globalmente, se necessário
        if (response.status === 401) {
          localStorage.removeItem('dyson_auth_token');
          // Possibilidade de disparar um evento para o AuthContext deslogar
          window.dispatchEvent(new Event('auth-unauthorized'));
        }
        
        const errorData = await response.json().catch(() => ({}));
        throw new Error(errorData.message || `API Error: ${response.status}`);
      }

      // Evita tentar parsear JSON em respostas vazias (204 No Content)
      const text = await response.text();
      return text ? JSON.parse(text) : null;
    } catch (error) {
      console.error(`Error requesting ${endpoint}:`, error);
      throw error;
    }
  }

  // --- Metrics ---
  async getMetrics() {
    return this.fetchWithAuth('/node/status', { method: 'GET' });
  }

  async getWalletBalance(walletAddress?: string) {
    const address = walletAddress
      || localStorage.getItem('dyson_wallet_address')
      || '';
    return this.fetchWithAuth('/wallet/balance', {
      method: 'POST',
      body: JSON.stringify({ walletAddress: address }),
    });
  }

  // --- Inferência / Chat ---
  // Utilizamos fetch puro aqui pois o ChatView pode precisar ler streams de resposta.
  // Para SSE (Server-Sent Events) ou WebSockets, outras abordagens seriam adicionadas aqui.
  async sendPrompt(message: string, sessionId: string) {
    return this.fetchWithAuth('/chat', {
      method: 'POST',
      body: JSON.stringify({ message, sessionId })
    });
  }
}

export const api = new ApiClient();

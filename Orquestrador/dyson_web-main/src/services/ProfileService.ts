const BASE_URL = import.meta.env.VITE_API_URL || 'http://localhost:5001/api';

export interface UserProfileData {
  id: string;
  personalName: string;
  userName: string;
  nickname: string;
  email: string;
  walletAddress: string;
  authMethod: string;
  createdAt: string;
}

export class ProfileService {
  private getHeaders(): HeadersInit {
    const token = localStorage.getItem('dyson_auth_token');
    return {
      'Content-Type': 'application/json',
      'Authorization': token ? `Bearer ${token}` : '',
    };
  }

  async getMe(): Promise<UserProfileData | null> {
    try {
      const response = await fetch(`${BASE_URL}/session/me`, {
        method: 'GET',
        headers: this.getHeaders(),
      });

      if (!response.ok) {
        if (response.status === 401 || response.status === 404) return null;
        throw new Error('Falha ao buscar perfil do usuário.');
      }

      return await response.json();
    } catch (err) {
      console.error('ProfileService: Erro ao buscar perfil:', err);
      return null;
    }
  }

  async updateMe(data: { personalName: string; userName: string; nickname: string }): Promise<boolean> {
    try {
      const response = await fetch(`${BASE_URL}/session/me`, {
        method: 'PUT',
        headers: this.getHeaders(),
        body: JSON.stringify(data),
      });

      if (!response.ok) {
        throw new Error('Falha ao atualizar perfil do usuário.');
      }

      return true;
    } catch (err) {
      console.error('ProfileService: Erro ao atualizar perfil:', err);
      return false;
    }
  }

  async getWalletBalance(walletAddress: string): Promise<number> {
    try {
      const response = await fetch(`${BASE_URL}/wallet/balance`, {
        method: 'POST',
        headers: this.getHeaders(),
        body: JSON.stringify({ walletAddress }),
      });

      if (!response.ok) {
        throw new Error('Falha ao buscar saldo da carteira.');
      }

      const data = await response.json();
      return data.balance || 0;
    } catch (err) {
      console.error('ProfileService: Erro ao buscar saldo:', err);
      return 0;
    }
  }

  async getWalletHistory(walletAddress: string): Promise<any[]> {
    try {
      const response = await fetch(`${BASE_URL}/wallet/history`, {
        method: 'POST',
        headers: this.getHeaders(),
        body: JSON.stringify({ walletAddress }),
      });

      if (!response.ok) {
        throw new Error('Falha ao buscar histórico da carteira.');
      }

      return await response.json();
    } catch (err) {
      console.error('ProfileService: Erro ao buscar histórico:', err);
      return [];
    }
  }

  async getContracts(walletAddress: string): Promise<any[]> {
    try {
      const response = await fetch(`${BASE_URL}/wallet/contracts`, {
        method: 'POST',
        headers: this.getHeaders(),
        body: JSON.stringify({ walletAddress }),
      });

      if (!response.ok) {
        throw new Error('Falha ao buscar contratos da carteira.');
      }

      return await response.json();
    } catch (err) {
      console.error('ProfileService: Erro ao buscar contratos:', err);
      return [];
    }
  }

  async getAiContracts(walletAddress: string): Promise<any[]> {
    try {
      const response = await fetch(`${BASE_URL}/wallet/ai-contracts`, {
        method: 'POST',
        headers: this.getHeaders(),
        body: JSON.stringify({ walletAddress }),
      });

      if (!response.ok) {
        throw new Error('Falha ao buscar AI contracts da carteira.');
      }

      return await response.json();
    } catch (err) {
      console.error('ProfileService: Erro ao buscar AI contracts:', err);
      return [];
    }
  }

  async createAiContract(walletAddress: string, name: string, promptTemplate: string): Promise<boolean> {
    try {
      const response = await fetch(`${BASE_URL}/wallet/create-ai-contract`, {
        method: 'POST',
        headers: this.getHeaders(),
        body: JSON.stringify({ walletAddress, name, promptTemplate }),
      });

      if (!response.ok) {
        throw new Error('Falha ao criar ai contract.');
      }

      return true;
    } catch (err) {
      console.error('ProfileService: Erro ao criar ai contract:', err);
      return false;
    }
  }

  async createSmartContract(walletAddress: string, name: string, type: string): Promise<boolean> {
    try {
      const response = await fetch(`${BASE_URL}/wallet/create-smart-contract`, {
        method: 'POST',
        headers: this.getHeaders(),
        body: JSON.stringify({ walletAddress, name, type }),
      });

      if (!response.ok) {
        throw new Error('Falha ao criar smart contract.');
      }

      return true;
    } catch (err) {
      console.error('ProfileService: Erro ao criar smart contract:', err);
      return false;
    }
  }

  async transferDtc(fromAddress: string, toAddress: string, amount: number, notes?: string): Promise<boolean> {
    try {
      const response = await fetch(`${BASE_URL}/wallet/transfer`, {
        method: 'POST',
        headers: this.getHeaders(),
        body: JSON.stringify({ fromAddress, toAddress, amount, notes }),
      });

      if (!response.ok) {
        throw new Error('Falha ao processar transferência.');
      }

      return true;
    } catch (err) {
      console.error('ProfileService: Erro ao transferir DTC:', err);
      return false;
    }
  }
}

export const profileService = new ProfileService();

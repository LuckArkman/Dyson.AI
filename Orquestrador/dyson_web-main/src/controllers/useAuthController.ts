import { useState } from 'react';
import { authService } from '../services/AuthService';

export function useAuthController() {
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const login = async (identity: string, passphrase: string) => {
    setIsLoading(true);
    setError(null);
    try {
      await authService.login(identity, passphrase);
    } catch (err: any) {
      setError(err.message || 'Falha ao autenticar o nó. Verifique as credenciais.');
      throw err;
    } finally {
      setIsLoading(false);
    }
  };

  const register = async (identity: string, passphrase: string) => {
    setIsLoading(true);
    setError(null);
    try {
      await authService.register(identity, passphrase);
    } catch (err: any) {
      setError(err.message || 'Falha ao registrar o nó.');
      throw err;
    } finally {
      setIsLoading(false);
    }
  };

  return {
    login,
    register,
    isLoading,
    error,
    clearError: () => setError(null)
  };
}

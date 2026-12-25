import React, { createContext, useContext, useState, useEffect, useCallback } from 'react';
import { authService } from '../services/AuthService';
import { profileService } from '../services/ProfileService';

interface UserData {
  identity: string;
  id?: string;
  personalName?: string;
  userName?: string;
  nickname?: string;
  email?: string;
  walletAddress?: string;
  authMethod?: string;
  createdAt?: string;
}

interface AuthContextType {
  isAuthenticated: boolean;
  user: UserData | null;
  login: (identity: string, passphrase: string) => Promise<void>;
  register: (identity: string, passphrase: string) => Promise<void>;
  logout: () => void;
  checkAuth: () => void;
}

const AuthContext = createContext<AuthContextType | undefined>(undefined);

export function AuthProvider({ children }: { children: React.ReactNode }) {
  const [isAuthenticated, setIsAuthenticated] = useState<boolean>(false);
  const [user, setUser] = useState<UserData | null>(null);

  const checkAuth = useCallback(async () => {
    const token = authService.getToken();
    if (token) {
      try {
        const parts = token.split('.');
        if (parts.length !== 3) throw new Error('Malformed JWT');
        const payload = JSON.parse(atob(parts[1]));
        if (payload.exp && Date.now() >= payload.exp * 1000) {
          throw new Error('Expired JWT');
        }

        const fallbackIdentity = payload.email || payload.sub || payload.unique_name || payload.name || 'Node_Ativo';
        const tokenWallet = payload.wallet_address;
        if (tokenWallet) {
          localStorage.setItem('dyson_wallet_address', tokenWallet);
        }

        setIsAuthenticated(true);
        setUser((prev) => prev || { identity: fallbackIdentity, walletAddress: tokenWallet });

        const profile = await profileService.getMe();
        if (profile) {
          if (profile.walletAddress) {
            localStorage.setItem('dyson_wallet_address', profile.walletAddress);
          }
          setUser({
            identity: profile.personalName || profile.email || fallbackIdentity,
            ...profile
          });
        }
      } catch {
        localStorage.removeItem('dyson_auth_token');
        localStorage.removeItem('dyson_wallet_address');
        setIsAuthenticated(false);
        setUser(null);
      }
    } else {
      localStorage.removeItem('dyson_wallet_address');
      setIsAuthenticated(false);
      setUser(null);
    }
  }, []);

  useEffect(() => {
    checkAuth();

    const handleUnauthorized = () => {
      authService.logout();
      checkAuth();
    };

    window.addEventListener('auth-unauthorized', handleUnauthorized);
    return () => window.removeEventListener('auth-unauthorized', handleUnauthorized);
  }, [checkAuth]);

  // Os métodos login/register agora dependem do Controller na View, 
  // mas o Contexto expõe wrappers simples caso componentes profundos precisem.
  const login = async (identity: string, passphrase: string) => {
    await authService.login(identity, passphrase);
    checkAuth();
  };

  const register = async (identity: string, passphrase: string) => {
    await authService.register(identity, passphrase);
    checkAuth();
  };

  const logout = () => {
    authService.logout();
    checkAuth();
  };

  return (
    <AuthContext.Provider value={{ isAuthenticated, user, login, register, logout, checkAuth }}>
      {children}
    </AuthContext.Provider>
  );
}

export function useAuth() {
  const context = useContext(AuthContext);
  if (context === undefined) {
    throw new Error('useAuth must be used within an AuthProvider');
  }
  return context;
}

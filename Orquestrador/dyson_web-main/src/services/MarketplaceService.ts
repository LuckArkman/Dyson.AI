const BASE_URL = import.meta.env.VITE_API_URL || 'http://localhost:5001/api';

export interface CandlePoint {
  time: string;
  o: number;
  c: number;
  h: number;
  l: number;
  volume: number;
}

export interface MarketPrice {
  price: number;
  changePercent: number;
}

export interface MarketTrade {
  id: string;
  type: 'buy' | 'sell';
  amount: number;
  price: number;
  time: string;
}

export class MarketplaceService {
  private getHeaders(): HeadersInit {
    const token = localStorage.getItem('dyson_auth_token');
    return {
      'Content-Type': 'application/json',
      'Authorization': token ? `Bearer ${token}` : '',
    };
  }

  async getPrice(): Promise<MarketPrice> {
    try {
      const response = await fetch(`${BASE_URL}/marketplace/price`, {
        method: 'GET',
        headers: this.getHeaders(),
      });
      if (!response.ok) throw new Error('Falha ao buscar preço');
      return await response.json();
    } catch (err) {
      console.error(err);
      return { price: 1.45, changePercent: 0 };
    }
  }

  async getTrades(): Promise<MarketTrade[]> {
    try {
      const response = await fetch(`${BASE_URL}/marketplace/trades`, {
        method: 'GET',
        headers: this.getHeaders(),
      });
      if (!response.ok) throw new Error('Falha ao buscar trades');
      return await response.json();
    } catch (err) {
      console.error(err);
      return [];
    }
  }

  async getCandles(minutes = 60): Promise<CandlePoint[]> {
    try {
      const response = await fetch(`${BASE_URL}/marketplace/candles?minutes=${minutes}`, {
        method: 'GET',
        headers: this.getHeaders(),
      });
      if (!response.ok) throw new Error('Falha ao buscar candles');
      const raw: any[] = await response.json();
      return raw.map(c => ({
        time: new Date(c.time).toLocaleTimeString('pt-BR', { hour: '2-digit', minute: '2-digit' }),
        o: Number(c.open),
        c: Number(c.close),
        h: Number(c.high),
        l: Number(c.low),
        volume: Number(c.volume),
      }));
    } catch (err) {
      console.error(err);
      return [];
    }
  }

  async buyDtc(walletAddress: string, amount: number): Promise<boolean> {
    try {
      const response = await fetch(`${BASE_URL}/marketplace/buy`, {
        method: 'POST',
        headers: this.getHeaders(),
        body: JSON.stringify({ walletAddress, amount }),
      });
      return response.ok;
    } catch (err) {
      console.error(err);
      return false;
    }
  }

  async sellDtc(walletAddress: string, amount: number): Promise<boolean> {
    try {
      const response = await fetch(`${BASE_URL}/marketplace/sell`, {
        method: 'POST',
        headers: this.getHeaders(),
        body: JSON.stringify({ walletAddress, amount }),
      });
      return response.ok;
    } catch (err) {
      console.error(err);
      return false;
    }
  }
}

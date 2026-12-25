import React from 'react';

export interface CandleDataPoint {
  time: string;
  o: number;
  c: number;
  h: number;
  l: number;
  volume: number;
  isUp?: boolean;
}

export function CandlestickChart({ data }: { data: CandleDataPoint[] }) {
  if (!data || data.length === 0) return null;
  const minVal = Math.min(...data.map(d => d.l));
  const maxVal = Math.max(...data.map(d => d.h));
  const padding = (maxVal - minVal) * 0.1;
  const minScale = minVal - padding;
  const maxScale = maxVal + padding;
  const range = maxScale - minScale || 1;
  const maxVolume = Math.max(...data.map(d => d.volume)) || 1;

  const ma9 = data.map((_, i, arr) => {
    if (i < 8) return null;
    const sum = arr.slice(i - 8, i + 1).reduce((acc, curr) => acc + curr.c, 0);
    return sum / 9;
  });

  const ma21 = data.map((_, i, arr) => {
    if (i < 20) return null;
    const sum = arr.slice(i - 20, i + 1).reduce((acc, curr) => acc + curr.c, 0);
    return sum / 21;
  });

  const getPoints = (maArray: (number | null)[]) => {
    return maArray.map((val, i) => {
      if (val === null) return null;
      const x = i * 20 + 10;
      const y = 150 - ((val - minScale) / range) * 150;
      return `${x},${y}`;
    }).filter(p => p !== null).join(' ');
  };

  return (
    <div className="w-full h-full relative group">
      <svg className="w-full h-full" viewBox={`0 0 ${data.length * 20} 200`} preserveAspectRatio="none">
        {/* Grid Background */}
        <rect x="0" y="0" width={`${data.length * 20}`} height="200" fill="transparent" />
        
        {/* Horizontal Grid */}
        {Array.from({ length: 5 }).map((_, i) => {
          const y = (i / 4) * 150;
          return <line key={`h-${i}`} x1="0" y1={y} x2={`${data.length * 20}`} y2={y} stroke="rgba(255,255,255,0.05)" strokeWidth="1" strokeDasharray="2 2" />
        })}

        {/* Volume & Candles */}
        {data.map((d, i) => {
          const isUp = d.c >= d.o;
          const color = isUp ? '#10b981' : '#ef4444';
          const volumeColor = isUp ? '#22c55e' : '#ef4444';
          const x = i * 20 + 10;
          
          const yH = 150 - ((d.h - minScale) / range) * 150;
          const yL = 150 - ((d.l - minScale) / range) * 150;
          const yO = 150 - ((d.o - minScale) / range) * 150;
          const yC = 150 - ((d.c - minScale) / range) * 150;
          
          const bodyTop = Math.min(yO, yC);
          const bodyBottom = Math.max(yO, yC);
          const bodyHeight = Math.max(1, bodyBottom - bodyTop);

          const volHeight = (d.volume / maxVolume) * 40;
          const yVol = 200 - volHeight;

          return (
            <g key={i}>
              {/* Wick */}
              <line x1={x} y1={yH} x2={x} y2={yL} stroke={color} strokeWidth="1" opacity={0.8} />
              {/* Body */}
              <rect x={x - 4} y={bodyTop} width="8" height={bodyHeight} fill={color} opacity={0.9} />
              {/* Volume */}
              <rect x={x - 4} y={yVol} width="8" height={volHeight} fill={volumeColor} opacity={0.3} />
            </g>
          );
        })}

        {/* Moving Averages */}
        <polyline points={getPoints(ma21)} fill="none" stroke="#2563eb" strokeWidth="1" opacity={0.7} />
        <polyline points={getPoints(ma9)} fill="none" stroke="#4ade80" strokeWidth="1" opacity={0.8} />
      </svg>
    </div>
  );
}

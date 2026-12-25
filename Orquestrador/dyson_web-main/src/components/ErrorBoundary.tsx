import React, { Component, ErrorInfo, ReactNode } from 'react';

interface Props {
  children?: ReactNode;
  fallback?: ReactNode;
}

interface State {
  hasError: boolean;
  error: Error | null;
}

export class ErrorBoundary extends Component<Props, State> {
  declare props: Readonly<Props>;
  public state: State = {
    hasError: false,
    error: null
  };

  public static getDerivedStateFromError(error: Error): State {
    return { hasError: true, error };
  }

  public componentDidCatch(error: Error, errorInfo: ErrorInfo) {
    console.error('Uncaught error:', error, errorInfo);
  }

  public render() {
    if (this.state.hasError) {
      if (this.props.fallback) {
        return this.props.fallback;
      }
      return (
        <div className="min-h-screen flex items-center justify-center bg-[#050505] p-4 text-white">
          <div className="max-w-2xl bg-red-500/10 border border-red-500/20 p-6 rounded-xl space-y-4 w-full">
            <h2 className="text-xl font-bold flex items-center gap-2 text-red-500">
              Application Error
            </h2>
            <div className="text-sm font-mono bg-black/50 p-4 rounded overflow-auto border border-white/5">
              <span className="text-red-400 font-bold">
                {import.meta.env.DEV ? this.state.error?.toString() : 'Ocorreu um erro inesperado na interface.'}
              </span>
            </div>
            <button
              onClick={() => window.location.reload()}
              className="mt-4 px-4 py-2 bg-red-500/20 text-red-400 rounded hover:bg-red-500/30 transition border border-red-500/30"
            >
              Reload Page
            </button>
          </div>
        </div>
      );
    }

    return this.props.children;
  }
}

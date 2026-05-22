import axios, { type AxiosError } from 'axios';
import type { QueryFunctionContext } from '@tanstack/react-query';

const api = axios.create({
  baseURL: process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000/api',
  timeout: 60000,
  headers: { 'Content-Type': 'application/json' },
});

function formatApiErrorMessage(err: AxiosError<{ message?: string; detail?: unknown }>): string {
  const data = err.response?.data;
  if (data && typeof data === 'object') {
    if (typeof data.message === 'string' && data.message) return data.message;
    const d = data.detail;
    if (typeof d === 'string' && d) return d;
    if (Array.isArray(d)) {
      return d
        .map((item: unknown) =>
          typeof item === 'object' && item !== null && 'msg' in item
            ? String((item as { msg: string }).msg)
            : JSON.stringify(item)
        )
        .join('; ');
    }
  }
  return err.message;
}

function normalizeMarketArg(arg?: string | QueryFunctionContext): string | undefined {
  return typeof arg === 'string' ? arg : undefined;
}

api.interceptors.response.use(
  (res) => res.data,
  (err: AxiosError<{ message?: string; detail?: unknown }>) => {
    const status = err.response?.status;
    const url = err.config?.url;
    const msg = formatApiErrorMessage(err);
    const line = `[${status ?? 'network'}] ${url ?? ''} — ${msg}`;
    if (status !== undefined && status < 500) {
      console.warn('API:', line);
    } else {
      console.error('API:', line);
    }
    return Promise.reject(err);
  }
);

export default api;

// ==================== 数据管理 ====================
export const dataApi = {
  getStocks: (params?: Record<string, any>) => api.get('/data/stocks', { params }),
  getStockDetail: (tsCode: string) => api.get(`/data/stocks/${tsCode}`),
  getStockDaily: (tsCode: string, params?: Record<string, any>) =>
    api.get(`/data/stocks/${tsCode}/daily`, { params }),
  getMarketOverview: (market?: string | QueryFunctionContext) => {
    const m = normalizeMarketArg(market);
    return api.get('/data/market/overview', { params: m ? { market: m } : {} });
  },
  // A 股同步
  syncFull: () => api.post('/data/sync/full'),
  syncIncremental: () => api.post('/data/sync/incremental'),
  getSyncStatus: (market?: string | QueryFunctionContext) => {
    const m = normalizeMarketArg(market);
    return api.get('/data/sync/status', { params: m ? { market: m } : {} });
  },
  convertQlib: (market: string = 'CN') => api.post(`/data/convert-qlib/${market}`),
  syncFinancialIndicators: () => api.post('/data/sync/financial-indicators'),
  syncIndexWeights: () => api.post('/data/sync/index-weights'),
  getIndexWeightsCount: () => api.get('/data/index-weights/count'),
  // 港股同步
  syncHkFull: () => api.post('/data/sync/hk/full'),
  syncHkIncremental: () => api.post('/data/sync/hk/incremental'),
  // 美股同步
  syncUsFull: () => api.post('/data/sync/us/full'),
  syncUsIncremental: () => api.post('/data/sync/us/incremental'),
};

// ==================== 因子分析 ====================
export const factorApi = {
  getFactors: (params?: Record<string, any>) => api.get('/factor/factors', { params }),
  createFactor: (data: any) => api.post('/factor/factors', data),
  getFactorDetail: (id: number) => api.get(`/factor/factors/${id}`),
  deleteFactor: (id: number) => api.delete(`/factor/factors/${id}`),
  analyzeFactor: (id: number, params: any) => api.post(`/factor/factors/${id}/analyze`, params),
  getFactorValues: (id: number, params?: Record<string, any>) =>
    api.get(`/factor/factors/${id}/values`, { params }),
  getCorrelation: (params: any) => api.get('/factor/factors/correlation', { params }),
};

// ==================== 模型训练 ====================
export const modelApi = {
  getModels: (params?: Record<string, any>) => api.get('/model/models', { params }),
  getModelDetail: (id: number) => api.get(`/model/models/${id}`),
  trainModel: (data: any) => api.post('/model/train', data),
  trainWalkForward: (data: any) => api.post('/model/train/walk-forward', data),
  previewWalkForward: (wfConfig: any) => api.post('/model/train/walk-forward/preview', wfConfig),
  getTrainTasks: (params?: Record<string, any>) => api.get('/model/trains', { params }),
  getTrainStatus: (taskId: number) => api.get(`/model/train/${taskId}/status`),
  rerunTask: (taskId: number, data?: any) => api.post(`/model/train/${taskId}/rerun`, data),
  cancelTask: (taskId: number) => api.post(`/model/train/${taskId}/cancel`),
  deleteTask: (taskId: number) => api.delete(`/model/train/${taskId}`),
  getPredictions: (modelId: number, params?: Record<string, any>) =>
    api.get(`/model/models/${modelId}/predictions`, { params }),
  getLatestPredictions: (params?: Record<string, any>) =>
    api.get('/model/predictions/latest', { params }),
  activateModel: (modelId: number) => api.post(`/model/models/${modelId}/activate`),
  deleteModel: (modelId: number) => api.delete(`/model/models/${modelId}`),
  trainEnsemble: (data: any) => api.post('/model/train/ensemble', data),
  checkModelsHealth: () => api.get('/model/models/health'),
  getModelHealth: (modelId: number) => api.get(`/model/models/${modelId}/health`),
  blendPredictions: (data: any) => api.post('/model/models/blend', data),
  votePredictions: (data: any) => api.post('/model/models/vote', data),
  triggerPrediction: (modelId: number, tradeDate?: string) =>
    api.post(`/model/models/${modelId}/predict`, { trade_date: tradeDate }),
};

export function createTrainingWs(taskId: number): WebSocket | null {
  if (typeof window === 'undefined') return null;
  const wsBase = (process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000/api')
    .replace(/^http/, 'ws');
  return new WebSocket(`${wsBase}/ws/training/${taskId}`);
}

// ==================== 策略回测 ====================
export const backtestApi = {
  runBacktest: (data: any) => api.post('/backtest/run', data),
  getTasks: (params?: Record<string, any>) => api.get('/backtest/tasks', { params }),
  getTaskDetail: (taskId: number) => api.get(`/backtest/tasks/${taskId}`),
  getTaskTrades: (taskId: number, params?: Record<string, any>) =>
    api.get(`/backtest/tasks/${taskId}/trades`, { params }),
  getTaskNav: (taskId: number) => api.get(`/backtest/tasks/${taskId}/nav`),
  getTaskProgress: (taskId: number) => api.get(`/backtest/tasks/${taskId}/progress`),
  deleteTask: (taskId: number) => api.delete(`/backtest/tasks/${taskId}`),
};

// ==================== 模拟交易 ====================
export const tradingApi = {
  createAccount: (data: any) => api.post('/trading/accounts', data),
  getAccounts: () => api.get('/trading/accounts'),
  getAccountDetail: (id: number) => api.get(`/trading/accounts/${id}`),
  getPositions: (id: number) => api.get(`/trading/accounts/${id}/positions`),
  getOrders: (id: number, params?: Record<string, any>) =>
    api.get(`/trading/accounts/${id}/orders`, { params }),
  getNav: (id: number) => api.get(`/trading/accounts/${id}/nav`),
  rebalance: (id: number) => api.post(`/trading/accounts/${id}/rebalance`),
  updateAccount: (id: number, data: any) => api.patch(`/trading/accounts/${id}`, data),
};

// ==================== 信号推送 ====================
export const signalApi = {
  getConfigs: () => api.get('/signal/configs'),
  createConfig: (data: any) => api.post('/signal/configs', data),
  updateConfig: (id: number, data: any) => api.patch(`/signal/configs/${id}`, data),
  deleteConfig: (id: number) => api.delete(`/signal/configs/${id}`),
  testPush: (id: number) => api.post(`/signal/test/${id}`),
  getLogs: (params?: Record<string, any>) => api.get('/signal/logs', { params }),
};

import axios from 'axios';

const API_BASE = import.meta.env.VITE_API_URL || '';

const api = axios.create({
  baseURL: API_BASE,
  timeout: 120000,
});

api.interceptors.request.use((config) => {
  const token = localStorage.getItem('siteshield_token');
  if (token) {
    config.headers.Authorization = `Bearer ${token}`;
  }
  return config;
});

api.interceptors.response.use(
  (resp) => resp,
  (err) => {
    if (err.response?.status === 401 && !err.config?.url?.includes('/api/auth/login')) {
      localStorage.removeItem('siteshield_token');
    }
    return Promise.reject(err);
  }
);

export const authApi = {
  login: (data) => api.post('/api/auth/login', data).then((r) => r.data),
  register: (data) => api.post('/api/auth/register', data).then((r) => r.data),
  me: () => api.get('/api/auth/me').then((r) => r.data),
};

export const dashboardApi = {
  summary: () => api.get('/api/dashboard/summary').then((r) => r.data),
  trends: () => api.get('/api/dashboard/trends').then((r) => r.data),
  violations: () => api.get('/api/dashboard/violations').then((r) => r.data),
};

export const inspectionApi = {
  list: () => api.get('/api/inspection').then((r) => r.data),
  inspectImage: (file) => {
    const fd = new FormData();
    fd.append('file', file);
    return api.post('/api/inspection/image', fd, {
      headers: { 'Content-Type': 'multipart/form-data' },
    }).then((r) => r.data);
  },
  getInspection: (id) => api.get(`/api/inspection/${id}`).then((r) => r.data),
  getDetections: (id) => api.get(`/api/inspection/${id}/detections`).then((r) => r.data),
  annotatedImageUrl: (id) => `${API_BASE}/api/inspection/${id}/annotated-image`,
  anomalyHeatmapUrl: (id) => `${API_BASE}/api/inspection/${id}/anomaly-heatmap`,

  inspectVideo: (file) => {
    const fd = new FormData();
    fd.append('file', file);
    return api.post('/api/inspection/video', fd, {
      headers: { 'Content-Type': 'multipart/form-data' },
    }).then((r) => r.data);
  },
  getVideoStatus: (id) => api.get(`/api/inspection/video/${id}/status`).then((r) => r.data),
  getVideoResults: (id) => api.get(`/api/inspection/video/${id}/results`).then((r) => r.data),
  annotatedVideoUrl: (id) => `${API_BASE}/api/inspection/video/${id}/annotated-video`,
};

export const incidentsApi = {
  list: (params) => api.get('/api/incidents', { params }).then((r) => r.data),
  get: (id) => api.get(`/api/incidents/${id}`).then((r) => r.data),
  review: (id, data) => api.patch(`/api/incidents/${id}/review`, data).then((r) => r.data),
  exportCsv: (params) =>
    api.get('/api/incidents/export', { params, responseType: 'blob' }).then((r) => r.data),
};

export const modelApi = {
  metrics: () => api.get('/api/model/metrics').then((r) => r.data),
  status: () => api.get('/api/model/status').then((r) => r.data),
  train: (data) => api.post('/api/model/train', data).then((r) => r.data),
  trainingStatus: () => api.get('/api/model/training-status').then((r) => r.data),
  artifactUrl: (filename) => `${API_BASE}/api/model/artifacts/${filename}`,
};

export const settingsApi = {
  get: () => api.get('/api/settings').then((r) => r.data),
  update: (data) => api.patch('/api/settings', data).then((r) => r.data),
};

export default api;

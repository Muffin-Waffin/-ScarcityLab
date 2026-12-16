/** Typed API client for ScarcityLab backend. */

export async function apiFetch<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  const text = await res.text();
  let data: any = null;
  try {
    data = text ? JSON.parse(text) : {};
  } catch {
    throw new Error(`Server returned unexpected non-JSON response (${res.status}).`);
  }
  if (!res.ok) {
    const msg = data?.error?.message || data?.error || `Request failed (${res.status})`;
    throw new Error(msg);
  }
  return data as T;
}

export const api = {
  overview: () => apiFetch<any>('/api/overview'),
  version: () => apiFetch<any>('/api/version'),
  getSettings: () => apiFetch<any>('/api/settings'),
  patchSettings: (body: Record<string, unknown>) =>
    apiFetch<any>('/api/settings', {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    }),

  listProjects: () => apiFetch<any>('/api/projects'),
  createProject: (name: string, description: string) =>
    apiFetch<any>('/api/projects', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ name, description }),
    }),

  listDatasets: () => apiFetch<any>('/api/datasets'),
  registerSample: (sampleName: string, projectId?: string) =>
    apiFetch<any>(
      `/api/datasets/samples/${sampleName}${projectId ? `?project_id=${projectId}` : ''}`,
      { method: 'POST' }
    ),
  getDataset: (datasetId: string) => apiFetch<any>(`/api/datasets/${datasetId}`),
  deleteDataset: (datasetId: string) =>
    apiFetch<any>(`/api/datasets/${datasetId}`, { method: 'DELETE' }),
  getVersion: (datasetId: string, versionId: string) =>
    apiFetch<any>(`/api/datasets/${datasetId}/versions/${versionId}`),
  previewVersion: (datasetId: string, versionId: string, page = 1) =>
    apiFetch<any>(`/api/datasets/${datasetId}/versions/${versionId}/preview?page=${page}&page_size=15`),
  updateSchema: (datasetId: string, versionId: string, confirmedSchema: unknown) =>
    apiFetch<any>(`/api/datasets/${datasetId}/versions/${versionId}/schema`, {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ confirmed_schema: confirmedSchema }),
    }),
  updatePiiActions: (datasetId: string, versionId: string, piiActions: Record<string, string>) =>
    apiFetch<any>(`/api/datasets/${datasetId}/versions/${versionId}/pii-actions`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ pii_actions: piiActions }),
    }),

  listExperiments: () => apiFetch<any>('/api/experiments'),
  validateExperiment: (payload: Record<string, unknown>) =>
    apiFetch<any>('/api/experiments/validate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  createExperiment: (payload: Record<string, unknown>) =>
    apiFetch<any>('/api/experiments', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  launchRun: (experimentId: string) =>
    apiFetch<any>(`/api/experiments/${experimentId}/runs`, { method: 'POST' }),

  getRunStatus: (runId: string) => apiFetch<any>(`/api/runs/${runId}/status`),
  cancelRun: (runId: string) => apiFetch<any>(`/api/runs/${runId}/cancel`, { method: 'POST' }),
  retryRun: (runId: string) => apiFetch<any>(`/api/runs/${runId}/retry-failed`, { method: 'POST' }),
  getRunResults: (runId: string) => apiFetch<any>(`/api/runs/${runId}/results`),
  getSyntheticPreview: (runId: string, view: string, page: number, feature?: string, artifactId?: string, search?: string) => {
    const q = new URLSearchParams({ view, page: String(page), page_size: '15' });
    if (feature) q.set('feature', feature);
    if (artifactId) q.set('artifact_id', artifactId);
    if (search) q.set('search', search);
    return apiFetch<any>(`/api/runs/${runId}/synthetic/preview?${q.toString()}`);
  },

  createReport: (runId: string) => apiFetch<any>(`/api/runs/${runId}/reports`, { method: 'POST' }),
  listReports: () => apiFetch<any>('/api/reports'),

  // Conversational Research Workbench (ScarcityLab 2.0)
  listConversations: (projectId?: string) =>
    apiFetch<any>(`/api/conversations${projectId ? `?project_id=${projectId}` : ''}`),
  createConversation: (projectId: string, title = 'New Research Session') =>
    apiFetch<any>('/api/conversations', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ project_id: projectId, title }),
    }),
  getConversation: (conversationId: string) => apiFetch<any>(`/api/conversations/${conversationId}`),
  patchConversation: (conversationId: string, updates: Record<string, unknown>) =>
    apiFetch<any>(`/api/conversations/${conversationId}`, {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(updates),
    }),
  deleteConversation: (conversationId: string) =>
    apiFetch<any>(`/api/conversations/${conversationId}`, { method: 'DELETE' }),
  uploadDatasetFile: async (file: File, projectId: string) => {
    const fd = new FormData();
    fd.append('file', file);
    fd.append('project_id', projectId);
    return apiFetch<any>('/api/datasets/upload', { method: 'POST', body: fd });
  },
  approveAction: (approvalId: string, updatedConfig?: Record<string, unknown>) =>
    apiFetch<any>(`/api/approvals/${approvalId}/approve`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(updatedConfig ? { updated_config: updatedConfig } : {}),
    }),
  rejectAction: (approvalId: string) =>
    apiFetch<any>(`/api/approvals/${approvalId}/reject`, { method: 'POST' }),
};

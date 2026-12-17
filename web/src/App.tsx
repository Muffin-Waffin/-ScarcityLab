import { useEffect, useRef, useState } from 'react';
import { ThemeModal, type ThemeModalConfig } from './components/ThemeModal';
import { ArtifactWorkspace } from './features/ArtifactWorkspace';
import { AuthGate } from './features/AuthGate';
import { ExperimentConfigCard } from './features/ExperimentConfigCard';
import { LandingPage } from './features/LandingPage';
import { api, apiUrl, getAuthToken, setAuthToken } from './lib/api';
import type { Project, ThemeMode } from './lib/types';

const SUGGESTED_PROMPTS = [
  'Analyse my dataset and identify potential data-quality issues.',
  'Help me design an experiment to test synthetic data augmentation.',
  'Compare Gaussian Copula, CTGAN, TVAE and SMOTE.',
  'Explain how synthetic data affects model performance under limited data availability.',
];

const DEFAULT_LEFT_W = 260;

function clamp(n: number, min: number, max: number) {
  return Math.max(min, Math.min(max, n));
}

function readSavedWidth(key: string, fallback: number, min: number, max: number) {
  const raw = Number(localStorage.getItem(key));
  return Number.isFinite(raw) && raw > 0 ? clamp(raw, min, max) : fallback;
}

function renderMarkdown(text: string) {
  const lines = text.split('\n');
  return lines.map((line, i) => {
    if (line.startsWith('### ')) {
      return <h3 key={i}>{line.slice(4)}</h3>;
    }
    if (line.startsWith('- ')) {
      return (
        <div key={i} style={{ paddingLeft: 12, margin: '3px 0' }}>
          • <span dangerouslySetInnerHTML={{ __html: formatInline(line.slice(2)) }} />
        </div>
      );
    }
    if (/^\d+\.\s/.test(line)) {
      return (
        <div key={i} style={{ paddingLeft: 8, margin: '3px 0' }}>
          <span dangerouslySetInnerHTML={{ __html: formatInline(line) }} />
        </div>
      );
    }
    if (line.trim() === '') return <div key={i} style={{ height: 8 }} />;
    return <p key={i} style={{ margin: '4px 0' }} dangerouslySetInnerHTML={{ __html: formatInline(line) }} />;
  });
}

function formatInline(s: string): string {
  return s
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>')
    .replace(/\*(.+?)\*/g, '<em>$1</em>')
    .replace(/`([^`]+)`/g, '<code>$1</code>');
}

export function App() {
  const messagesEndRef = useRef<HTMLDivElement>(null);

  const [view, setView] = useState<'landing' | 'workbench'>(() =>
    window.location.hash.startsWith('#/workbench') ? 'workbench' : 'landing'
  );
  const [activePillar, setActivePillar] = useState<'overview' | 'generation' | 'testing' | 'assistant'>('overview');
  const [genArtifact, setGenArtifact] = useState<any>({ type: 'workspace_experiment_new', mode: 'standalone', title: 'Generate Dataset' });
  const [testArtifact, setTestArtifact] = useState<any>({ type: 'workspace_experiments', title: 'Experiments' });
  const [overviewArtifact, setOverviewArtifact] = useState<any>({ type: 'workspace_overview', title: 'Overview' });
  const [theme, setTheme] = useState<ThemeMode>(() =>
    localStorage.getItem('scarcitylab-theme') === 'dark' ? 'dark' : 'light'
  );

  // Collapsible & Resizable sidebar + Research Assistant drawer
  const [sidebarOpen, setSidebarOpen] = useState(true);
  const [assistantOpen, setAssistantOpen] = useState(false);
  const [leftWidth, setLeftWidth] = useState(() =>
    readSavedWidth('scarcitylab-left-w', DEFAULT_LEFT_W, 210, 400)
  );
  const [resizingSide, setResizingSide] = useState<'left' | null>(null);
  const [showAllProjects, setShowAllProjects] = useState(false);

  const [projects, setProjects] = useState<Project[]>([]);
  const [activeProjectId, setActiveProjectId] = useState<string>('');
  const [newProjName, setNewProjName] = useState('');
  const [showNewProj, setShowNewProj] = useState(false);

  const [conversations, setConversations] = useState<any[]>([]);
  const [activeConv, setActiveConv] = useState<any>(null);
  const [messages, setMessages] = useState<any[]>([]);

  const [input, setInput] = useState('');
  const [streamingText, setStreamingText] = useState('');
  const [agentStatus, setAgentStatus] = useState('');
  const [sending, setSending] = useState(false);
  const [attachedVersion, setAttachedVersion] = useState<{ id: string; name: string } | null>(null);
  const [demoRunId, setDemoRunId] = useState<string | null>(null);
  const [error, setError] = useState('');
  const [modal, setModal] = useState<ThemeModalConfig | null>(null);

  const [currentUser, setCurrentUser] = useState<{ id: string; email: string; name: string } | null>(null);
  const [authLoaded, setAuthLoaded] = useState(false);
  const [authError, setAuthError] = useState('');
  const [showAuthModal, setShowAuthModal] = useState(false);

  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme);
    localStorage.setItem('scarcitylab-theme', theme);
  }, [theme]);

  useEffect(() => {
    const onHashChange = () => {
      setView(window.location.hash.startsWith('#/workbench') ? 'workbench' : 'landing');
    };
    window.addEventListener('hashchange', onHashChange);
    return () => window.removeEventListener('hashchange', onHashChange);
  }, []);

  // Drag-to-resize panes
  useEffect(() => {
    if (!resizingSide) return;

    document.body.style.cursor = 'col-resize';
    document.body.style.userSelect = 'none';

    const onMove = (e: PointerEvent) => {
      if (resizingSide === 'left') {
        const next = clamp(e.clientX, 210, 400);
        setLeftWidth(next);
        localStorage.setItem('scarcitylab-left-w', String(next));
      }
    };

    const onUp = () => {
      setResizingSide(null);
      document.body.style.cursor = '';
      document.body.style.userSelect = '';
    };

    window.addEventListener('pointermove', onMove);
    window.addEventListener('pointerup', onUp);
    return () => {
      window.removeEventListener('pointermove', onMove);
      window.removeEventListener('pointerup', onUp);
      document.body.style.cursor = '';
      document.body.style.userSelect = '';
    };
  }, [resizingSide]);

  function navigateTo(nextView: 'landing' | 'workbench') {
    setView(nextView);
    window.location.hash = nextView === 'workbench' ? '#/workbench' : '#/';
  }

  async function refreshSidebar(selectConvId?: string) {
    const [ov, convRes] = await Promise.all([api.overview(), api.listConversations()]);
    const projs: Project[] = ov.projects || [];
    setProjects(projs);
    if (!activeProjectId && projs.length) setActiveProjectId(projs[0].id);

    const demo = (ov.recent_runs || []).find((r: any) => r.is_demo);
    if (demo) {
      setDemoRunId(demo.id);
      setTestArtifact((prev: any) =>
        prev?.run_id ? prev : { type: 'scarcity_curve', run_id: demo.id, title: 'Sample Experiment: credit_g' }
      );
    }

    const convs = convRes.conversations || [];
    setConversations(convs);

    const targetId = selectConvId || localStorage.getItem('scarcitylab-conv-id');
    if (targetId && convs.some((c: any) => c.id === targetId)) {
      await openConversation(targetId);
    }
  }

  useEffect(() => {
    const hash = window.location.hash;
    if (hash.includes('?')) {
      const q = new URLSearchParams(hash.split('?')[1]);
      const oauthTok = q.get('oauth_token');
      const oErr = q.get('auth_error');
      if (oauthTok) {
        setAuthToken(oauthTok);
        window.location.hash = '#/workbench';
      } else if (oErr) {
        setAuthError(oErr);
        window.location.hash = '#/workbench';
      }
    }

    api
      .authMe()
      .then((res) => {
        setCurrentUser(res.user || null);
        setAuthLoaded(true);
        if (res.user) {
          refreshSidebar().catch((e) => setError(e.message));
        }
      })
      .catch(() => {
        setAuthLoaded(true);
      });
  }, []);

  async function handleAuthSuccess(user: { id: string; email: string; name: string }) {
    localStorage.removeItem('scarcitylab-conv-id');
    localStorage.removeItem('scarcitylab-last-version-id');
    setCurrentUser(user);
    setAuthError('');
    setShowAuthModal(false);
    setActiveProjectId('');
    setActiveConv(null);
    setMessages([]);
    await refreshSidebar();
  }

  async function handleLogout() {
    await api.authLogout().catch(() => {});
    localStorage.removeItem('scarcitylab-conv-id');
    localStorage.removeItem('scarcitylab-last-version-id');
    setCurrentUser(null);
    setActiveProjectId('');
    setActiveConv(null);
    setMessages([]);
  }

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages.length, streamingText]);

  async function openConversation(convId: string) {
    const data = await api.getConversation(convId);
    setActiveConv(data.conversation);
    setActiveProjectId(data.conversation.project_id);
    setMessages(data.messages || []);
    localStorage.setItem('scarcitylab-conv-id', convId);

    const msgs = data.messages || [];
    for (let i = msgs.length - 1; i >= 0; i--) {
      const arts = (msgs[i].artifacts || []).filter((a: any) => a.type !== 'dataset_attachment');
      if (arts.length) {
        const a = arts[0];
        if (['dataset_profile', 'workspace_datasets', 'synthetic_explorer', 'workspace_exports'].includes(a.type)) {
          setGenArtifact(a);
        } else {
          setTestArtifact(a);
        }
        break;
      }
    }
  }

  async function handleNewSession() {
    const pid = activeProjectId || projects[0]?.id;
    const res = await api.createConversation(pid, 'New Research Session');
    await refreshSidebar(res.conversation.id);
  }

  function handleRenameConv(conv: any) {
    setModal({
      mode: 'prompt',
      title: 'Rename research session',
      initialValue: conv.title,
      placeholder: 'Session title...',
      confirmLabel: 'Save',
      onConfirm: async (next) => {
        if (!next) return;
        await api.patchConversation(conv.id, { title: next });
        await refreshSidebar(conv.id);
      },
    });
  }

  function handleDeleteConv(conv: any) {
    setModal({
      mode: 'confirm',
      title: 'Delete research session?',
      message: `This will permanently delete "${conv.title}" and its conversation history.`,
      confirmLabel: 'Delete session',
      danger: true,
      onConfirm: async () => {
        await api.deleteConversation(conv.id);
        if (activeConv?.id === conv.id) {
          setActiveConv(null);
          setMessages([]);
          localStorage.removeItem('scarcitylab-conv-id');
        }
        await refreshSidebar();
      },
    });
  }

  async function handleCreateProject(e: React.FormEvent) {
    e.preventDefault();
    if (!newProjName.trim()) return;
    const res = await api.createProject(newProjName.trim(), '');
    setNewProjName('');
    setShowNewProj(false);
    setActiveProjectId(res.project.id);
    await refreshSidebar();
  }

  async function handleUploadCsv(file: File) {
    setError('');
    try {
      const pid = activeProjectId || projects[0]?.id;
      const res = await api.uploadDatasetFile(file, pid);
      setAttachedVersion({ id: res.version.id, name: `${res.dataset.name} (${res.version.row_count} rows)` });
      const profArt = {
        type: 'dataset_profile',
        dataset_id: res.dataset.id,
        version_id: res.version.id,
        title: `Dataset Profile: ${res.dataset.name}`,
      };
      setGenArtifact(profArt);
    } catch (err: any) {
      setError(err.message);
    }
  }

  async function handleAttachSample(sampleName: string) {
    setError('');
    try {
      const pid = activeProjectId || projects[0]?.id;
      const res = await api.registerSample(sampleName, pid);
      setAttachedVersion({ id: res.version.id, name: `${res.dataset.name} (${res.version.row_count} rows)` });
      const profArt = {
        type: 'dataset_profile',
        dataset_id: res.dataset.id,
        version_id: res.version.id,
        title: `Dataset Profile: ${res.dataset.name}`,
      };
      setGenArtifact(profArt);
    } catch (err: any) {
      setError(err.message);
    }
  }

  async function sendMessage(textOverride?: string, forceNewSession = false) {
    const content = (textOverride ?? input).trim();
    if (!content || sending) return;
    setError('');
    setSending(true);
    if (!textOverride) setInput('');

    try {
      let convId = forceNewSession ? undefined : activeConv?.id;
      if (!convId) {
        const pid = activeProjectId || projects[0]?.id;
        const created = await api.createConversation(pid, 'New Research Session');
        convId = created.conversation.id;
        setActiveConv(created.conversation);
        setMessages([]);
        localStorage.setItem('scarcitylab-conv-id', convId);
      }

      const tempUserMsg = {
        id: `tmp-${Date.now()}`,
        role: 'user',
        content,
        artifacts: attachedVersion ? [{ type: 'dataset_attachment', version_id: attachedVersion.id }] : [],
      };
      setMessages((prev) => [...prev, tempUserMsg]);
      setStreamingText('');

      const tok = getAuthToken();
      const streamHeaders: Record<string, string> = { 'Content-Type': 'application/json' };
      if (tok) streamHeaders['Authorization'] = `Bearer ${tok}`;
      const res = await fetch(apiUrl(`/api/conversations/${convId}/messages/stream`), {
        method: 'POST',
        credentials: 'include',
        headers: streamHeaders,
        body: JSON.stringify({
          content,
          attached_version_id: attachedVersion?.id || null,
        }),
      });
      setAttachedVersion(null);

      if (!res.ok || !res.body) {
        const errData = await res.json().catch(() => ({}));
        throw new Error(errData?.error?.message || 'Failed to send message');
      }

      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = '';

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const events = buffer.split('\n\n');
        buffer = events.pop() || '';
        for (const ev of events) {
          const lines = ev.split('\n');
          const eventName = lines.find((l) => l.startsWith('event:'))?.slice(6).trim();
          const dataStr = lines.find((l) => l.startsWith('data:'))?.slice(5).trim();
          if (!dataStr) continue;
          const payload = JSON.parse(dataStr);
          if (eventName === 'status') {
            setAgentStatus(payload.status || '');
          } else if (eventName === 'delta') {
            setAgentStatus('');
            setStreamingText((prev) => prev + payload.text);
          } else if (eventName === 'error') {
            throw new Error(payload.message || 'Agent request failed');
          } else if (eventName === 'done') {
            setAgentStatus('');
            setStreamingText('');
            setStreamingText('');
            setActiveConv(payload.conversation);
            setMessages((prev) => [
              ...prev.filter((m) => m.id !== tempUserMsg.id),
              payload.user_message,
              payload.assistant_message,
            ]);
            const arts = (payload.assistant_message.artifacts || []).filter(
              (a: any) => a.type !== 'dataset_attachment'
            );
            if (arts.length) {
              const a = arts[0];
              if (['dataset_profile', 'workspace_datasets', 'synthetic_explorer', 'workspace_exports'].includes(a.type)) {
                setGenArtifact(a);
              } else {
                setTestArtifact(a);
              }
            }
            const convRes = await api.listConversations();
            setConversations(convRes.conversations || []);
          }
        }
      }
    } catch (err: any) {
      setError(err.message);
      setStreamingText('');
      setAgentStatus('');
    } finally {
      setSending(false);
    }
  }

  if (view === 'landing') {
    return (
      <LandingPage
        theme={theme}
        onToggleTheme={() => setTheme((t) => (t === 'light' ? 'dark' : 'light'))}
        onEnterWorkbench={(opts) => {
          navigateTo('workbench');
          if (opts?.openBenchmarkRunId) {
            const art = {
              type: 'scarcity_curve',
              run_id: opts.openBenchmarkRunId,
              title: 'Sample Experiment: credit_g',
            };
            setTestArtifact(art);
            setActivePillar('testing');
          }
          if (opts?.prompt) {
            setActivePillar('assistant');
            void sendMessage(opts.prompt, true);
          }
        }}
      />
    );
  }

  if (authLoaded && (!currentUser || showAuthModal)) {
    return (
      <AuthGate
        allowCancel={true}
        initialError={authError}
        onCancel={() => {
          setShowAuthModal(false);
          if (!currentUser) navigateTo('landing');
        }}
        onAuthenticated={handleAuthSuccess}
      />
    );
  }

  const visibleConversations = showAllProjects
    ? conversations
    : conversations.filter((c) => !activeProjectId || c.project_id === activeProjectId);

  const activeProjectName =
    projects.find((p) => p.id === activeProjectId)?.name || 'Default Project';

  return (
    <div className="wb-shell">
      {/* REGION A: LEFT SIDEBAR */}
      <aside
        className={`wb-sidebar ${sidebarOpen ? '' : 'wb-sidebar--collapsed'}`}
        style={sidebarOpen ? { width: leftWidth } : undefined}
        aria-label="Workspace sidebar"
      >
        <div className="wb-sidebar__top">
          <div className="wb-brand">
            <button
              type="button"
              className="wb-brand__name wb-brand__btn"
              onClick={() => navigateTo('landing')}
              title="Back to ScarcityLab Overview"
            >
              <span className="wb-brand__dot" />
              <span>ScarcityLab</span>
            </button>
            <button
              type="button"
              className="wb-icon-btn"
              onClick={() => setSidebarOpen(false)}
              title="Collapse sidebar"
            >
              ‹
            </button>
          </div>

          <button
            type="button"
            className="btn btn--primary"
            style={{ width: '100%', height: 32, fontSize: 12.5, marginBottom: 10 }}
            onClick={handleNewSession}
          >
            + New Session
          </button>

          <div className="wb-project-row">
            <select
              className="input"
              aria-label="Active project"
              value={activeProjectId}
              onChange={(e) => setActiveProjectId(e.target.value)}
              style={{ flex: 1, height: 28, fontSize: 12 }}
            >
              {projects.map((p) => (
                <option key={p.id} value={p.id}>
                  {p.name}
                </option>
              ))}
            </select>
            <button
              type="button"
              className="btn btn--outline"
              style={{ height: 28, width: 28, padding: 0 }}
              onClick={() => setShowNewProj((v) => !v)}
              title="New project"
            >
              +
            </button>
          </div>

          {showNewProj && (
            <form onSubmit={handleCreateProject} className="wb-new-proj">
              <input
                className="input"
                placeholder="Project name..."
                value={newProjName}
                onChange={(e) => setNewProjName(e.target.value)}
                style={{ flex: 1, height: 28, fontSize: 12 }}
              />
              <button type="submit" className="btn btn--primary" style={{ height: 28, padding: '0 10px', fontSize: 12 }}>
                Add
              </button>
            </form>
          )}
        </div>

        {/* Uncluttered Sessions List */}
        <div className="wb-sidebar__scroll">
          <div className="wb-nav-head">
            <span className="wb-nav-label" style={{ padding: 0 }}>
              Sessions ({visibleConversations.length})
            </span>
            {projects.length > 1 && (
              <button
                type="button"
                className="wb-text-btn"
                onClick={() => setShowAllProjects((v) => !v)}
              >
                {showAllProjects ? 'Active only' : 'All'}
              </button>
            )}
          </div>

          {visibleConversations.length === 0 ? (
            <div className="wb-empty-note">No sessions in this project yet.</div>
          ) : (
            <div className="wb-conv-list">
              {visibleConversations.map((c) => (
                <div
                  key={c.id}
                  className="wb-conv-item"
                  data-active={activeConv?.id === c.id}
                  onClick={() => openConversation(c.id)}
                >
                  <span className="wb-conv-title" title={c.title}>
                    {c.title}
                  </span>
                  <span className="wb-conv-actions" onClick={(e) => e.stopPropagation()}>
                    <button
                      type="button"
                      className="wb-icon-btn"
                      title="Rename"
                      onClick={() => handleRenameConv(c)}
                    >
                      ✎
                    </button>
                    <button
                      type="button"
                      className="wb-icon-btn"
                      title="Delete"
                      onClick={() => handleDeleteConv(c)}
                    >
                      ×
                    </button>
                  </span>
                </div>
              ))}
            </div>
          )}

          {/* Organized Sidebar: Data Generation | Data Testing | Workspace */}
          <div className="wb-nav-group" style={{ marginTop: 16 }}>
            <div className="wb-nav-label">Data Generation</div>
            <div className="wb-tool-grid" style={{ marginBottom: 12 }}>
              <button
                type="button"
                className="wb-tool-tile"
                data-active={activePillar === 'generation' && genArtifact?.type === 'workspace_experiment_new'}
                onClick={() => {
                  setGenArtifact({ type: 'workspace_experiment_new', mode: 'standalone', title: 'Generate Dataset' });
                  setActivePillar('generation');
                }}
              >
                Generate Data
              </button>
              <button
                type="button"
                className="wb-tool-tile"
                data-active={activePillar === 'generation' && (genArtifact?.type === 'workspace_datasets' || genArtifact?.type === 'dataset_profile')}
                onClick={() => {
                  setGenArtifact({ type: 'workspace_datasets', title: 'Datasets & PII' });
                  setActivePillar('generation');
                }}
              >
                Datasets &amp; PII
              </button>
              <button
                type="button"
                className="wb-tool-tile"
                data-active={activePillar === 'generation' && genArtifact?.type === 'workspace_exports'}
                onClick={() => {
                  setGenArtifact({ type: 'workspace_exports', title: 'Exports' });
                  setActivePillar('generation');
                }}
              >
                Exports
              </button>
            </div>

            <div className="wb-nav-label">Data Testing</div>
            <div className="wb-tool-grid" style={{ marginBottom: 12 }}>
              <button
                type="button"
                className="wb-tool-tile"
                data-active={activePillar === 'testing' && testArtifact?.type === 'workspace_experiment_new'}
                onClick={() => {
                  setTestArtifact({ type: 'workspace_experiment_new', mode: 'augmentation', title: 'Augmentation Lab' });
                  setActivePillar('testing');
                }}
              >
                Augmentation Lab
              </button>
              <button
                type="button"
                className="wb-tool-tile"
                data-active={activePillar === 'testing' && testArtifact?.type === 'workspace_experiments'}
                onClick={() => {
                  setTestArtifact({ type: 'workspace_experiments', title: 'Experiments' });
                  setActivePillar('testing');
                }}
              >
                Experiments
              </button>
              <button
                type="button"
                className="wb-tool-tile"
                data-active={activePillar === 'testing' && testArtifact?.type === 'scarcity_curve'}
                onClick={() => {
                  const rid = testArtifact?.run_id || demoRunId;
                  setTestArtifact(rid ? { type: 'scarcity_curve', run_id: rid, title: 'Results Lab' } : { type: 'workspace_experiments', title: 'Experiments' });
                  setActivePillar('testing');
                }}
              >
                Results Lab
              </button>
              <button
                type="button"
                className="wb-tool-tile"
                data-active={activePillar === 'testing' && testArtifact?.type === 'workspace_reports'}
                onClick={() => {
                  setTestArtifact({ type: 'workspace_reports', title: 'Reports' });
                  setActivePillar('testing');
                }}
              >
                Reports
              </button>
            </div>

            <div className="wb-nav-label">Workspace</div>
            <div className="wb-tool-grid">
              <button
                type="button"
                className="wb-tool-tile"
                data-active={activePillar === 'overview' && overviewArtifact?.type === 'workspace_overview'}
                onClick={() => {
                  setOverviewArtifact({ type: 'workspace_overview', title: 'Overview' });
                  setActivePillar('overview');
                }}
              >
                Overview
              </button>
              <button
                type="button"
                className="wb-tool-tile"
                data-active={activePillar === 'overview' && overviewArtifact?.type === 'workspace_settings'}
                onClick={() => {
                  setOverviewArtifact({ type: 'workspace_settings', title: 'Settings' });
                  setActivePillar('overview');
                }}
              >
                Settings
              </button>
            </div>
          </div>
        </div>

        {/* Minimal Footer + User Account */}
        <div className="wb-sidebar__foot" style={{ flexDirection: 'column', gap: 6 }}>
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', width: '100%', gap: 6 }}>
            <span style={{ fontSize: 11.5, color: 'var(--muted)', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }} title={currentUser?.email || 'Local Workspace'}>
              {currentUser ? currentUser.name : 'Local Workspace'}
            </span>
            {currentUser ? (
              <button type="button" className="wb-text-btn" onClick={handleLogout}>
                Sign out
              </button>
            ) : (
              <button type="button" className="wb-text-btn" onClick={() => setShowAuthModal(true)}>
                Sign in
              </button>
            )}
          </div>
          <div style={{ display: 'flex', gap: 8, width: '100%' }}>
            <button
              type="button"
              className="btn btn--outline"
              style={{ flex: 1, height: 28, fontSize: 11.5 }}
              onClick={() => navigateTo('landing')}
            >
              Landing
            </button>
            <button
              type="button"
              className="btn btn--outline"
              style={{ flex: 1, height: 28, fontSize: 11.5 }}
              onClick={() => setTheme((t) => (t === 'light' ? 'dark' : 'light'))}
            >
              {theme === 'light' ? 'Dark' : 'Light'}
            </button>
          </div>
        </div>
      </aside>

      {/* Left Resize Splitter */}
      {sidebarOpen && (
        <div
          role="separator"
          aria-orientation="vertical"
          aria-label="Resize sidebar"
          className={`wb-resizer ${resizingSide === 'left' ? 'wb-resizer--active' : ''}`}
          onPointerDown={() => setResizingSide('left')}
          onDoubleClick={() => {
            setLeftWidth(DEFAULT_LEFT_W);
            localStorage.setItem('scarcitylab-left-w', String(DEFAULT_LEFT_W));
          }}
          title="Drag to resize sidebar (double-click to reset)"
        />
      )}

      {/* REGION B: CENTRAL CONVERSATION WORKSPACE */}
      <main className="wb-center">
        <header className="wb-topbar">
          <div style={{ display: 'flex', alignItems: 'center', gap: 10, minWidth: 0 }}>
            {!sidebarOpen && (
              <button
                type="button"
                className="btn btn--outline"
                style={{ height: 30, padding: '0 9px' }}
                onClick={() => setSidebarOpen(true)}
                title="Expand sidebar"
              >
                ☰
              </button>
            )}
            <span className="pill" style={{ fontSize: 10.5 }}>
              {activeProjectName}
            </span>
            <div className="wb-tab-switch" role="tablist" aria-label="Workbench mode">
              <button
                type="button"
                role="tab"
                aria-selected={activePillar === 'overview'}
                className="wb-tab-btn"
                onClick={() => {
                  setOverviewArtifact({ type: 'workspace_overview', title: 'Overview' });
                  setActivePillar('overview');
                }}
              >
                Overview
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={activePillar === 'generation'}
                className="wb-tab-btn"
                onClick={() => setActivePillar('generation')}
              >
                Data Generation
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={activePillar === 'testing'}
                className="wb-tab-btn"
                onClick={() => setActivePillar('testing')}
              >
                Data Testing
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={activePillar === 'assistant'}
                className="wb-tab-btn"
                onClick={() => setActivePillar('assistant')}
              >
                Assistant
              </button>
            </div>
            {activePillar === 'assistant' && (
              <span className="wb-topbar__title">
                {activeConv ? activeConv.title : 'Research Assistant'}
              </span>
            )}
          </div>
          <div style={{ display: 'flex', gap: 8, alignItems: 'center', flexShrink: 0 }}>
            {activePillar !== 'assistant' && (
              <button
                type="button"
                className={`btn ${assistantOpen ? 'btn--primary' : 'btn--outline'}`}
                style={{ height: 30, fontSize: 12 }}
                onClick={() => setAssistantOpen((v) => !v)}
              >
                Ask Assistant
              </button>
            )}
            {demoRunId && (
              <button
                type="button"
                className="btn btn--outline"
                style={{ height: 30, fontSize: 12 }}
                onClick={() => {
                  const art = {
                    type: 'scarcity_curve',
                    run_id: demoRunId,
                    title: 'Sample Experiment: credit_g',
                  };
                  setTestArtifact(art);
                  setActivePillar('testing');
                }}
              >
                credit_g Benchmark
              </button>
            )}
          </div>
        </header>

        {activePillar === 'overview' ? (
          <div className="wb-exp-workspace">
            <div className="wb-exp-body">
              <ArtifactWorkspace
                artifact={overviewArtifact}
                theme={theme}
                onSetTheme={setTheme}
                onSelectArtifact={(a) => {
                  if (a.mode === 'standalone' || ['workspace_datasets', 'dataset_profile', 'workspace_exports'].includes(a.type)) {
                    setGenArtifact(a);
                    setActivePillar('generation');
                  } else if (['workspace_experiments', 'workspace_experiment_new', 'execution_monitor', 'scarcity_curve', 'workspace_reports'].includes(a.type)) {
                    setTestArtifact(a);
                    setActivePillar('testing');
                  } else {
                    setOverviewArtifact(a);
                  }
                }}
                onAskAgent={(prompt) => {
                  setActivePillar('assistant');
                  void sendMessage(prompt);
                }}
              />
            </div>
          </div>
        ) : activePillar === 'generation' ? (
          <div className="wb-exp-workspace">
            <div className="wb-exp-subbar">
              {[
                ['+ Generate Dataset (Studio)', { type: 'workspace_experiment_new', mode: 'standalone', title: 'Generate Dataset' }],
                ['Datasets & PII Shield', { type: 'workspace_datasets', title: 'Datasets & PII' }],
                ['Synthetic Data Explorer', { type: 'synthetic_explorer', run_id: genArtifact?.run_id || testArtifact?.run_id || demoRunId, title: 'Data Explorer' }],
                ['Exports (CSV / Parquet)', { type: 'workspace_exports', title: 'Exports' }],
              ].map(([label, art]: any) => (
                <button
                  key={label}
                  type="button"
                  className="tab"
                  aria-selected={genArtifact?.type === art.type}
                  onClick={() => setGenArtifact(art)}
                >
                  {label}
                </button>
              ))}
            </div>
            <div className="wb-exp-body">
              <ArtifactWorkspace
                artifact={genArtifact}
                theme={theme}
                onSetTheme={setTheme}
                onSelectArtifact={(a) => setGenArtifact(a)}
                onAskAgent={(prompt) => {
                  setActivePillar('assistant');
                  void sendMessage(prompt);
                }}
              />
            </div>
          </div>
        ) : activePillar === 'testing' ? (
          <div className="wb-exp-workspace">
            <div className="wb-exp-subbar">
              {[
                ['+ Augmentation Lab', { type: 'workspace_experiment_new', mode: 'augmentation', title: 'Augmentation Lab' }],
                ['All Experiments', { type: 'workspace_experiments', title: 'Experiments' }],
                ['Results Lab', { type: 'scarcity_curve', run_id: testArtifact?.run_id || demoRunId, title: 'Results Lab' }],
                ['Reports (HTML / PDF)', { type: 'workspace_reports', title: 'Reports' }],
                ['Hypotheses', { type: 'workspace_hypotheses', title: 'Hypotheses' }],
              ].map(([label, art]: any) => (
                <button
                  key={label}
                  type="button"
                  className="tab"
                  aria-selected={testArtifact?.type === art.type}
                  onClick={() => setTestArtifact(art)}
                >
                  {label}
                </button>
              ))}
            </div>
            <div className="wb-exp-body">
              <ArtifactWorkspace
                artifact={testArtifact}
                theme={theme}
                onSetTheme={setTheme}
                onSelectArtifact={(a) => setTestArtifact(a)}
                onAskAgent={(prompt) => {
                  setActivePillar('assistant');
                  void sendMessage(prompt);
                }}
              />
            </div>
          </div>
        ) : (
          <>
        <div className="wb-messages">
          {error && (
            <div
              className="card"
              style={{
                borderColor: 'var(--danger)',
                color: 'var(--danger)',
                width: 'min(780px, 100%)',
                margin: '0 auto 16px',
              }}
            >
              {error}
            </div>
          )}

          {messages.length === 0 && !streamingText ? (
            <div className="wb-welcome">
              <p className="breadcrumb" style={{ color: 'var(--accent)' }}>
                CONVERSATIONAL SYNTHETIC DATA RESEARCH WORKBENCH
              </p>
              <h1 className="wb-welcome__h1">Your data. Your experiments. Your evidence.</h1>
              <p className="wb-welcome__sub">
                Explore synthetic data, investigate data scarcity, and discover whether generated
                data actually improves your machine-learning models.
              </p>

              <div className="wb-prompts">
                {SUGGESTED_PROMPTS.map((p) => (
                  <button
                    key={p}
                    type="button"
                    className="wb-prompt-card"
                    onClick={() => sendMessage(p)}
                  >
                    {p}
                  </button>
                ))}
              </div>

              <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap', marginBottom: 28 }}>
                <label className="btn btn--primary" style={{ cursor: 'pointer' }}>
                  <input
                    type="file"
                    accept=".csv"
                    style={{ display: 'none' }}
                    onChange={(e) => {
                      const f = e.target.files?.[0];
                      if (f) handleUploadCsv(f);
                    }}
                  />
                  Upload CSV Dataset
                </label>
                <button
                  type="button"
                  className="btn btn--outline"
                  onClick={() => handleAttachSample('credit_g')}
                >
                  Load credit_g Sample
                </button>
                <button
                  type="button"
                  className="btn btn--outline"
                  onClick={() => handleAttachSample('breast_cancer')}
                >
                  Load breast_cancer Sample
                </button>
                {demoRunId && (
                  <button
                    type="button"
                    className="btn btn--outline"
                    onClick={() => {
                      setTestArtifact({ type: 'scarcity_curve', run_id: demoRunId });
                      setActivePillar('testing');
                    }}
                  >
                    Explore Benchmark Results
                  </button>
                )}
              </div>
            </div>
          ) : (
            <div className="wb-stream">
              {messages.map((m) => (
                <div key={m.id} className={`wb-msg wb-msg--${m.role}`}>
                  <div className="wb-msg__role">
                    {m.role === 'user' ? 'Researcher' : 'ScarcityLab Agent'}
                  </div>
                  {m.role === 'assistant' && (m.tool_calls || []).length > 0 && (
                    <details className="wb-activity-timeline">
                      <summary>
                        Research Activity · {m.tool_calls.length} tool call{m.tool_calls.length > 1 ? 's' : ''}
                      </summary>
                      <div className="wb-activity-list">
                        {m.tool_calls.map((tc: any, tIdx: number) => (
                          <div key={tIdx} className="wb-activity-item">
                            <span className="pill pill--ok" style={{ fontSize: 10 }}>
                              {tc.tool}
                            </span>
                            <span className="tabular" style={{ fontSize: 11, color: 'var(--muted)' }}>
                              {tc.version_id || tc.experiment_id || tc.run_id || tc.report_id || 'completed'}
                            </span>
                          </div>
                        ))}
                      </div>
                    </details>
                  )}
                  <div className="wb-msg__bubble">
                    {m.role === 'user' ? m.content : renderMarkdown(m.content)}
                  </div>
                  {(m.artifacts || []).map((art: any, idx: number) => {
                    if (art.type === 'dataset_attachment') {
                      return (
                        <span key={idx} className="pill pill--info">
                          Attached dataset version: {art.version_id}
                        </span>
                      );
                    }
                    if (art.type === 'experiment_config') {
                      return (
                        <div key={idx} style={{ width: '100%' }}>
                          <ExperimentConfigCard
                            artifact={art}
                            onApproved={async (runId) => {
                              await openConversation(activeConv.id);
                              setTestArtifact({ type: 'execution_monitor', run_id: runId });
                              setActivePillar('testing');
                            }}
                            onRejected={() => openConversation(activeConv.id)}
                            onOpenArtifact={(a) => {
                              setTestArtifact(a);
                              setActivePillar('testing');
                            }}
                          />
                        </div>
                      );
                    }
                    return (
                      <div key={idx} className="wb-artifact-strip">
                        <button
                          type="button"
                          className="wb-artifact-chip"
                          onClick={() => {
                            if (['dataset_profile', 'workspace_datasets', 'synthetic_explorer', 'workspace_exports'].includes(art.type)) {
                              setGenArtifact(art);
                              setActivePillar('generation');
                            } else {
                              setTestArtifact(art);
                              setActivePillar('testing');
                            }
                          }}
                        >
                          Open {art.title || art.type} →
                        </button>
                      </div>
                    );
                  })}
                </div>
              ))}

              {agentStatus && !streamingText && (
                <div className="wb-msg wb-msg--assistant">
                  <div className="wb-msg__role">ScarcityLab Agent</div>
                  <div className="wb-msg__bubble" style={{ color: 'var(--muted)', fontStyle: 'italic' }}>
                    {agentStatus}
                  </div>
                </div>
              )}

              {streamingText && (
                <div className="wb-msg wb-msg--assistant">
                  <div className="wb-msg__role">ScarcityLab Agent</div>
                  <div className="wb-msg__bubble">{renderMarkdown(streamingText)}</div>
                </div>
              )}
              <div ref={messagesEndRef} />
            </div>
          )}
        </div>

        {/* COMPOSER */}
        <div className="wb-composer-wrap">
          <div className="wb-composer">
            {attachedVersion && (
              <div style={{ marginBottom: 6, display: 'flex', alignItems: 'center', gap: 8 }}>
                <span className="pill pill--ok">Dataset attached: {attachedVersion.name}</span>
                <button
                  type="button"
                  className="wb-icon-btn"
                  onClick={() => setAttachedVersion(null)}
                >
                  ×
                </button>
              </div>
            )}
            <textarea
              aria-label="Ask ScarcityLab research agent"
              placeholder="Ask about your dataset, design a scarcity experiment, or question experimental results..."
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter' && !e.shiftKey) {
                  e.preventDefault();
                  sendMessage();
                }
              }}
            />
            <div className="wb-composer__actions">
              <div style={{ display: 'flex', gap: 8, alignItems: 'center', flexWrap: 'wrap' }}>
                <label
                  className="btn btn--outline"
                  style={{ height: 28, fontSize: 12, cursor: 'pointer' }}
                >
                  <input
                    type="file"
                    accept=".csv"
                    style={{ display: 'none' }}
                    onChange={(e) => {
                      const f = e.target.files?.[0];
                      if (f) handleUploadCsv(f);
                    }}
                  />
                  + Attach CSV
                </label>
                <button
                  type="button"
                  className="btn btn--outline"
                  style={{ height: 28, fontSize: 12 }}
                  onClick={() => handleAttachSample('credit_g')}
                >
                  + credit_g
                </button>
                <button
                  type="button"
                  className="btn btn--outline"
                  style={{ height: 28, fontSize: 12 }}
                  onClick={() => handleAttachSample('breast_cancer')}
                >
                  + breast_cancer
                </button>
              </div>
              <button
                type="button"
                className="btn btn--primary"
                disabled={sending || !input.trim()}
                onClick={() => sendMessage()}
              >
                {sending ? 'Thinking...' : 'Send ↵'}
              </button>
            </div>
          </div>
        </div>
          </>
        )}
      </main>

      {/* Collapsible Right-Side Research Assistant Drawer */}
      {assistantOpen && activePillar !== 'assistant' && (
        <aside
          aria-label="Research Assistant panel"
          style={{
            width: 340,
            flexShrink: 0,
            background: 'var(--surface)',
            borderLeft: '1px solid var(--border)',
            display: 'flex',
            flexDirection: 'column',
            height: '100vh',
          }}
        >
          <div style={{ padding: '12px 14px', borderBottom: '1px solid var(--border)', display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
            <div>
              <strong style={{ fontSize: 13 }}>Research Assistant</strong>
              <div style={{ fontSize: 11, color: 'var(--muted)' }}>
                Context: {activePillar === 'generation' ? genArtifact?.title : activePillar === 'testing' ? testArtifact?.title : activeProjectName}
              </div>
            </div>
            <div style={{ display: 'flex', gap: 6 }}>
              <button type="button" className="btn btn--outline" style={{ height: 26, fontSize: 11, padding: '0 8px' }} onClick={() => setActivePillar('assistant')}>
                Expand
              </button>
              <button type="button" className="wb-icon-btn" onClick={() => setAssistantOpen(false)} title="Close assistant">
                ×
              </button>
            </div>
          </div>
          <div style={{ flex: 1, overflowY: 'auto', padding: 12, display: 'flex', flexDirection: 'column', gap: 10 }}>
            {messages.length === 0 ? (
              <div style={{ fontSize: 12.5, color: 'var(--muted)', lineHeight: 1.5 }}>
                Ask about the active dataset, experiment configuration, candidate rankings, or privacy diagnostics.
              </div>
            ) : (
              messages.slice(-8).map((m) => (
                <div key={m.id} className={`wb-msg wb-msg--${m.role}`} style={{ maxWidth: '100%' }}>
                  <div className="wb-msg__role" style={{ fontSize: 10.5 }}>
                    {m.role === 'user' ? 'You' : 'ScarcityLab Agent'}
                  </div>
                  <div className="wb-msg__bubble" style={{ fontSize: 12.5, padding: '8px 10px' }}>
                    {m.role === 'assistant' ? renderMarkdown(m.content) : m.content}
                  </div>
                </div>
              ))
            )}
            {streamingText && (
              <div className="wb-msg wb-msg--assistant" style={{ maxWidth: '100%' }}>
                <div className="wb-msg__bubble" style={{ fontSize: 12.5, padding: '8px 10px' }}>
                  {renderMarkdown(streamingText)}
                </div>
              </div>
            )}
          </div>
          <div style={{ padding: 10, borderTop: '1px solid var(--border)' }}>
            <div style={{ display: 'flex', gap: 6 }}>
              <input
                className="input"
                style={{ flex: 1, fontSize: 12.5 }}
                placeholder="Ask assistant..."
                value={input}
                onChange={(e) => setInput(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' && !e.shiftKey) {
                    e.preventDefault();
                    sendMessage();
                  }
                }}
              />
              <button type="button" className="btn btn--primary" style={{ height: 32, padding: '0 12px', fontSize: 12 }} disabled={sending || !input.trim()} onClick={() => sendMessage()}>
                {sending ? '...' : 'Ask'}
              </button>
            </div>
          </div>
        </aside>
      )}

      <ThemeModal modal={modal} onClose={() => setModal(null)} />
    </div>
  );
}

import { useEffect, useState } from 'react';

export interface ThemeModalConfig {
  mode: 'confirm' | 'prompt';
  title: string;
  message?: string;
  confirmLabel?: string;
  danger?: boolean;
  initialValue?: string;
  placeholder?: string;
  onConfirm: (value?: string) => void | Promise<void>;
}

export function ThemeModal({
  modal,
  onClose,
}: {
  modal: ThemeModalConfig | null;
  onClose: () => void;
}) {
  const [val, setVal] = useState('');
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    if (modal) {
      setVal(modal.initialValue ?? '');
      setBusy(false);
    }
  }, [modal]);

  useEffect(() => {
    if (!modal) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [modal, onClose]);

  if (!modal) return null;

  async function handleSubmit(e?: React.FormEvent) {
    e?.preventDefault();
    if (!modal || busy) return;
    if (modal.mode === 'prompt' && !val.trim()) return;
    setBusy(true);
    try {
      await modal.onConfirm(modal.mode === 'prompt' ? val.trim() : undefined);
      onClose();
    } finally {
      setBusy(false);
    }
  }

  return (
    <div
      className="wb-modal-backdrop"
      role="presentation"
      onClick={(e) => {
        if (e.target === e.currentTarget && !busy) onClose();
      }}
    >
      <form
        className="wb-modal"
        role="dialog"
        aria-modal="true"
        aria-labelledby="wb-modal-title"
        onSubmit={handleSubmit}
      >
        <div className="wb-modal__head">
          <h3 id="wb-modal-title" className="wb-modal__title">
            {modal.title}
          </h3>
          <button
            type="button"
            className="wb-icon-btn"
            onClick={onClose}
            disabled={busy}
            aria-label="Close dialog"
          >
            ×
          </button>
        </div>

        {modal.message && <p className="wb-modal__msg">{modal.message}</p>}

        {modal.mode === 'prompt' && (
          <input
            autoFocus
            className="input"
            style={{ width: '100%', marginTop: 10 }}
            value={val}
            placeholder={modal.placeholder || ''}
            onChange={(e) => setVal(e.target.value)}
          />
        )}

        <div className="wb-modal__actions">
          <button
            type="button"
            className="btn btn--outline"
            onClick={onClose}
            disabled={busy}
          >
            Cancel
          </button>
          <button
            type="submit"
            className={`btn ${modal.danger ? 'btn--danger' : 'btn--primary'}`}
            disabled={busy || (modal.mode === 'prompt' && !val.trim())}
          >
            {busy ? 'Working...' : modal.confirmLabel || 'Confirm'}
          </button>
        </div>
      </form>
    </div>
  );
}

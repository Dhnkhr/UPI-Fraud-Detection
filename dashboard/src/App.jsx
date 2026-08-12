import { useState, useEffect, useCallback, useRef } from 'react';
import './index.css';
import useWebSocket from './hooks/useWebSocket';

const API = 'http://localhost:8000';

/* ═══════════════════════════════════════════════════════
   RANDOMIZED TRANSACTION GENERATORS
   ═══════════════════════════════════════════════════════ */
const FALLBACK_VPAS = ['rahul.kumar@ybl', 'priya.sharma@paytm', 'amit.patel@oksbi', 'sneha.gupta@axl', 'vikram.singh@ibl'];
const BLACKLIST = ['crypto.trader@ybl', 'casino.chips@icici', 'urgent.medical.fund@paytm', 'unverified.store@oksbi', 'telegram.bets@axl'];

// Populated from feature store via /sample-vpas on mount
let KNOWN_VPAS = [...FALLBACK_VPAS];
fetch(`${API}/sample-vpas`)
  .then(r => r.json())
  .then(data => { if (data.vpas?.length > 0) KNOWN_VPAS = data.vpas; })
  .catch(() => {});

const pick = (arr) => arr[Math.floor(Math.random() * arr.length)];
const rand = (min, max) => Math.floor(Math.random() * (max - min + 1)) + min;
const randFloat = (min, max) => +(Math.random() * (max - min) + min).toFixed(2);

function generateNormal() {
  return {
    vpa: pick(KNOWN_VPAS),
    amount: pick([randFloat(50, 500), randFloat(100, 2000), randFloat(200, 5000), randFloat(10, 800)]),
    hour_of_day: rand(8, 22),
    day_of_week: rand(0, 6),
    is_new_vpa: 0,
    location_mismatch: 0,
    vpa_age_days: rand(90, 1800),
    receiver_txn_count: rand(10, 500),
  };
}

function generateSuspicious() {
  const pattern = pick(['night_high', 'velocity', 'device_loc', 'new_big']);
  const base = {
    vpa: pick(KNOWN_VPAS),
    day_of_week: rand(0, 6),
    receiver_txn_count: rand(1, 10),
  };
  switch (pattern) {
    case 'night_high':
      return {
        ...base, amount: randFloat(12000, 45000), hour_of_day: rand(1, 4),
        is_new_vpa: 1, location_mismatch: Math.random() < 0.5 ? 1 : 0, vpa_age_days: rand(5, 60)
      };
    case 'velocity':
      return {
        ...base, amount: randFloat(2000, 20000), hour_of_day: rand(0, 23),
        is_new_vpa: 0, location_mismatch: 0, vpa_age_days: rand(30, 300)
      };
    case 'device_loc':
      return {
        ...base, amount: randFloat(5000, 35000), hour_of_day: rand(0, 23),
        is_new_vpa: Math.random() < 0.5 ? 1 : 0, location_mismatch: 1, vpa_age_days: rand(10, 120)
      };
    default: // new_big
      return {
        ...base, amount: randFloat(20000, 60000), hour_of_day: rand(0, 23),
        is_new_vpa: 1, location_mismatch: 0, vpa_age_days: rand(0, 20)
      };
  }
}

function generateFraud() {
  return {
    vpa: pick(BLACKLIST),
    amount: randFloat(5000, 99000),
    hour_of_day: rand(0, 23),
    day_of_week: rand(0, 6),
    is_new_vpa: rand(0, 1),
    location_mismatch: rand(0, 1),
    vpa_age_days: rand(0, 100),
    receiver_txn_count: rand(0, 20),
  };
}

function generateRandom() {
  const r = Math.random();
  if (r < 0.75) return generateNormal();
  if (r < 0.93) return generateSuspicious();
  return generateFraud();
}

const GENERATORS = { normal: generateNormal, suspicious: generateSuspicious, fraud: generateFraud };

/* ═══════════════════════════════════════════════════════
   MANUAL TEST MODAL
   ═══════════════════════════════════════════════════════ */
function ManualTestModal({ onClose, onResult }) {
  const [form, setForm] = useState({
    vpa: '', amount: '', hour_of_day: 12,
    is_new_vpa: 0, device_change: 0, location_mismatch: 0,
    phone: '',
  });
  const [submitting, setSubmitting] = useState(false);
  const [result, setResult] = useState(null);

  const set = (k, v) => setForm(f => ({ ...f, [k]: v }));

  const handleSubmit = async () => {
    setSubmitting(true);
    try {
      const payload = {
        vpa: form.vpa || randomVPA(),
        amount: parseFloat(form.amount) || 1000,
        hour_of_day: form.hour_of_day,
        is_new_vpa: form.is_new_vpa,
        device_change: form.device_change,
        location_mismatch: form.location_mismatch,
        day_of_week: new Date().getDay(),
        vpa_age_days: 365,
        receiver_txn_count: 50,
        ...(form.phone ? { phone: form.phone } : {}),
      };
      const res = await fetch(`${API}/transaction`, {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      const data = await res.json();
      setResult(data);
      onResult({ ...payload, ...data, timestamp: Date.now() / 1000 });
    } catch (e) { console.error(e); }
    setSubmitting(false);
  };

  const scoreColor = !result ? '#94a3b8'
    : result.risk_score < 0.45 ? '#10b981'
    : result.risk_score < 0.75 ? '#f59e0b' : '#ef4444';

  return (
    <div className="modal-overlay" onClick={onClose}>
      <div className="modal" onClick={e => e.stopPropagation()}>
        <div className="modal__header">
          <div className="modal__title">Single Manual Test</div>
          <button className="modal__close" onClick={onClose}>×</button>
        </div>
        <div className="modal__body">
          <div className="form-grid">
            <div className="form-group">
              <label className="form-label">Sender VPA</label>
              <input className="form-input" placeholder="e.g. rahul.kumar@ybl"
                value={form.vpa} onChange={e => set('vpa', e.target.value)} />
            </div>
            <div className="form-group">
              <label className="form-label">Amount (₹)</label>
              <input className="form-input" type="number" placeholder="1000"
                value={form.amount} onChange={e => set('amount', e.target.value)} />
            </div>
            <div className="form-group form-group--full">
              <label className="form-label">WhatsApp Phone (optional)</label>
              <input className="form-input" type="tel" placeholder="+918003941383"
                value={form.phone} onChange={e => set('phone', e.target.value)} />
            </div>
            <div className="form-group form-group--full">
              <label className="form-label">Hour of Day ({form.hour_of_day}:00)</label>
              <div className="form-slider-wrap">
                <span className="form-slider-val">0</span>
                <input type="range" className="form-slider" min="0" max="23"
                  value={form.hour_of_day} onChange={e => set('hour_of_day', +e.target.value)} />
                <span className="form-slider-val">{form.hour_of_day}</span>
              </div>
            </div>
            <div className="form-group form-group--full">
              <label className="form-label">Risk Signals</label>
              <div className="toggles-row">
                {[['is_new_vpa', 'New VPA'], ['device_change', 'Device Change'], ['location_mismatch', 'Location Mismatch']].map(([k, label]) => (
                  <div key={k}
                    className={`toggle-chip ${form[k] ? 'toggle-chip--active' : ''}`}
                    onClick={() => set(k, form[k] ? 0 : 1)}>
                    <div className="toggle-dot" />
                    {label}
                  </div>
                ))}
              </div>
            </div>
          </div>

          {result && (
            <div className="manual-result">
              <div className="manual-result__header">
                <div className="manual-result__score" style={{ color: scoreColor }}>
                  {result.risk_score.toFixed(4)}
                </div>
                <span className={`decision-badge decision-badge--${result.decision.toLowerCase()}`}>
                  {result.decision === 'BLOCK' ? '' : result.decision === 'ALERT' ? '' : ''} {result.decision}
                </span>
              </div>
              <div className="manual-result__details">
                <div className="manual-result__detail">
                  <div className="manual-result__detail-val">{result.amount_zscore ?? 'N/A'}</div>
                  <div className="manual-result__detail-label">Z-Score</div>
                </div>
                <div className="manual-result__detail">
                  <div className="manual-result__detail-val">{result.latency?.total_sync_ms?.toFixed(1)}ms</div>
                  <div className="manual-result__detail-label">Latency</div>
                </div>
                <div className="manual-result__detail">
                  <div className="manual-result__detail-val">{result.short_circuit ? 'Yes' : 'No'}</div>
                  <div className="manual-result__detail-label">Short Circuit</div>
                </div>
              </div>
            </div>
          )}
        </div>
        <div className="modal__footer">
          <button className="btn-cancel" onClick={onClose}>Close</button>
          <button className="btn-submit" onClick={handleSubmit} disabled={submitting}>
            {submitting ? 'Scoring...' : 'Score Transaction'}
          </button>
        </div>
      </div>
    </div>
  );
}

/* ═══════════════════════════════════════════════════════
   BULK AUDIT MODAL
   ═══════════════════════════════════════════════════════ */
function BulkAuditModal({ onClose }) {
  const [file, setFile] = useState(null);
  const [dragActive, setDragActive] = useState(false);
  const [processing, setProcessing] = useState(false);
  const [progress, setProgress] = useState(0);
  const [results, setResults] = useState(null);
  const [error, setError] = useState('');
  const fileRef = useRef(null);

  const handleFile = (f) => {
    if (!f) return;
    const ext = f.name.split('.').pop().toLowerCase();
    if (!['json', 'csv'].includes(ext)) {
      setError('Only .json and .csv files are supported');
      return;
    }
    setFile(f);
    setError('');
    setResults(null);
  };

  const handleDrop = (e) => {
    e.preventDefault();
    setDragActive(false);
    handleFile(e.dataTransfer.files[0]);
  };

  const handleUpload = async () => {
    if (!file) return;
    setProcessing(true);
    setProgress(10);
    setError('');

    try {
      const ext = file.name.split('.').pop().toLowerCase();
      setProgress(30);

      if (ext === 'csv') {
        const formData = new FormData();
        formData.append('file', file);
        setProgress(50);
        const res = await fetch(`${API}/batch-audit/csv`, { method: 'POST', body: formData });
        setProgress(90);
        const data = await res.json();
        if (data.error) { setError(data.error); } else { setResults(data); }
      } else {
        const text = await file.text();
        const txns = JSON.parse(text);
        setProgress(50);
        const res = await fetch(`${API}/batch-audit`, {
          method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(txns),
        });
        setProgress(90);
        const data = await res.json();
        if (data.error) { setError(data.error); } else { setResults(data); }
      }
      setProgress(100);
    } catch (e) {
      setError(`Upload failed: ${e.message}`);
    }
    setProcessing(false);
  };

  const flagged = results?.flagged || [];
  const summary = results?.summary;

  return (
    <div className="modal-overlay" onClick={onClose}>
      <div className={`modal ${results ? 'modal--wide' : ''}`} onClick={e => e.stopPropagation()}>
        <div className="modal__header">
          <div className="modal__title">Bulk File Audit</div>
          <button className="modal__close" onClick={onClose}>×</button>
        </div>
        <div className="modal__body">
          {!results ? (
            <>
              <div
                className={`dropzone ${dragActive ? 'dropzone--active' : ''}`}
                onDragOver={e => { e.preventDefault(); setDragActive(true); }}
                onDragLeave={() => setDragActive(false)}
                onDrop={handleDrop}
                onClick={() => fileRef.current?.click()}
              >
                <div className="dropzone__icon"></div>
                <div className="dropzone__title">Drop your file here or click to browse</div>
                <div className="dropzone__hint">Accepts .json (array of transactions) or .csv files</div>
                {file && (
                  <div className="dropzone__file">{file.name} ({(file.size / 1024).toFixed(1)} KB)</div>
                )}
                <input ref={fileRef} type="file" accept=".json,.csv" hidden
                  onChange={e => handleFile(e.target.files[0])} />
              </div>

              {processing && (
                <div className="progress-wrap">
                  <div className="progress-label">
                    <span>Processing...</span>
                    <span>{progress}%</span>
                  </div>
                  <div className="progress-bar">
                    <div className="progress-fill" style={{ width: `${progress}%` }} />
                  </div>
                </div>
              )}

              {error && <p style={{ color: 'var(--accent-red)', marginTop: 12, fontSize: 13 }}>{error}</p>}
            </>
          ) : (
            <>
              <div className="audit-throughput">
                {summary.throughput} — ML inference: {summary.ml_inference_ms}ms
              </div>

              <div className="audit-summary">
                <div className="audit-stat">
                  <div className="audit-stat__value" style={{ color: 'var(--text-primary)' }}>{summary.total}</div>
                  <div className="audit-stat__label">Total</div>
                </div>
                <div className="audit-stat">
                  <div className="audit-stat__value" style={{ color: 'var(--accent-green)' }}>{summary.allowed}</div>
                  <div className="audit-stat__label">Allowed</div>
                </div>
                <div className="audit-stat">
                  <div className="audit-stat__value" style={{ color: 'var(--accent-yellow)' }}>{summary.alerted}</div>
                  <div className="audit-stat__label">Alerted</div>
                </div>
                <div className="audit-stat">
                  <div className="audit-stat__value" style={{ color: 'var(--accent-red)' }}>{summary.blocked}</div>
                  <div className="audit-stat__label">Blocked</div>
                </div>
              </div>

              {/* Evaluation metrics (shown when is_fraud column exists in CSV) */}
              {results?.evaluation && (
                <div style={{ marginBottom: 16 }}>
                  <div className="form-label" style={{ marginBottom: 8 }}>
                    Model Evaluation (vs Ground Truth)
                  </div>
                  <div className="audit-summary">
                    <div className="audit-stat">
                      <div className="audit-stat__value" style={{ color: 'var(--accent)' }}>
                        {(results.evaluation.precision * 100).toFixed(1)}%
                      </div>
                      <div className="audit-stat__label">Precision</div>
                    </div>
                    <div className="audit-stat">
                      <div className="audit-stat__value" style={{ color: 'var(--accent)' }}>
                        {(results.evaluation.recall * 100).toFixed(1)}%
                      </div>
                      <div className="audit-stat__label">Recall</div>
                    </div>
                    <div className="audit-stat">
                      <div className="audit-stat__value" style={{ color: 'var(--accent)' }}>
                        {(results.evaluation.f1_score * 100).toFixed(1)}%
                      </div>
                      <div className="audit-stat__label">F1 Score</div>
                    </div>
                    <div className="audit-stat">
                      <div className="audit-stat__value" style={{ color: 'var(--accent)' }}>
                        {(results.evaluation.accuracy * 100).toFixed(1)}%
                      </div>
                      <div className="audit-stat__label">Accuracy</div>
                    </div>
                  </div>
                  <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 8, marginTop: 8 }}>
                    <div className="audit-stat" style={{ padding: 8 }}>
                      <div className="audit-stat__value" style={{ color: 'var(--accent-green)', fontSize: 18 }}>
                        {results.evaluation.confusion_matrix.tp}
                      </div>
                      <div className="audit-stat__label">True Positive</div>
                    </div>
                    <div className="audit-stat" style={{ padding: 8 }}>
                      <div className="audit-stat__value" style={{ color: 'var(--accent-red)', fontSize: 18 }}>
                        {results.evaluation.confusion_matrix.fp}
                      </div>
                      <div className="audit-stat__label">False Positive</div>
                    </div>
                    <div className="audit-stat" style={{ padding: 8 }}>
                      <div className="audit-stat__value" style={{ color: 'var(--accent-green)', fontSize: 18 }}>
                        {results.evaluation.confusion_matrix.tn}
                      </div>
                      <div className="audit-stat__label">True Negative</div>
                    </div>
                    <div className="audit-stat" style={{ padding: 8 }}>
                      <div className="audit-stat__value" style={{ color: 'var(--accent-red)', fontSize: 18 }}>
                        {results.evaluation.confusion_matrix.fn}
                      </div>
                      <div className="audit-stat__label">False Negative</div>
                    </div>
                  </div>
                </div>
              )}

              {flagged.length > 0 ? (
                <>
                  <div className="form-label" style={{ marginBottom: 8 }}>
                    Flagged Transactions ({flagged.length})
                  </div>
                  <div className="audit-table-wrap">
                    <table className="audit-table">
                      <thead>
                        <tr>
                          <th>#</th><th>VPA</th><th>Amount</th><th>Z-Score</th><th>Risk</th><th>Decision</th>
                        </tr>
                      </thead>
                      <tbody>
                        {flagged.map((r, i) => (
                          <tr key={i}>
                            <td>{r.index + 1}</td>
                            <td style={{ fontFamily: 'var(--font-sans)', maxWidth: 160, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>{r.vpa}</td>
                            <td>₹{r.amount.toLocaleString()}</td>
                            <td>{r.amount_zscore}</td>
                            <td>{r.risk_score.toFixed(4)}</td>
                            <td><span className={`decision-badge decision-badge--${r.decision.toLowerCase()}`}>{r.decision}</span></td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </>
              ) : (
                <p className="explanation-placeholder" style={{ textAlign: 'center', padding: 20 }}>
                  All transactions passed — no flags raised.
                </p>
              )}
            </>
          )}
        </div>
        <div className="modal__footer">
          {results ? (
            <>
              <button className="btn-cancel" onClick={() => { setResults(null); setFile(null); setProgress(0); }}>
                ↩ New Audit
              </button>
              <button className="btn-cancel" onClick={onClose}>Close</button>
            </>
          ) : (
            <>
              <button className="btn-cancel" onClick={onClose}>Cancel</button>
              <button className="btn-submit" onClick={handleUpload} disabled={!file || processing}>
                {processing ? 'Processing...' : 'Run Audit'}
              </button>
            </>
          )}
        </div>
      </div>
    </div>
  );
}

/* ═══════════════════════════════════════════════════════
   SVG SPENDING CHART
   ═══════════════════════════════════════════════════════ */
function SpendingChart({ amounts, avgAmount, stdAmount }) {
  if (!amounts || amounts.length < 2) {
    return <p className="explanation-placeholder" style={{ textAlign: 'center', padding: 20 }}>Not enough data for chart (need ≥2 transactions).</p>;
  }

  const W = 500, H = 160, PAD = 30;
  const n = amounts.length;
  const maxVal = Math.max(...amounts, 1);
  const xStep = (W - PAD * 2) / Math.max(n - 1, 1);
  const yScale = (v) => H - PAD - ((v / maxVal) * (H - PAD * 2));

  const points = amounts.map((v, i) => `${PAD + i * xStep},${yScale(v)}`).join(' ');
  const avgY = yScale(avgAmount);
  const upperY = yScale(Math.min(avgAmount + 2 * stdAmount, maxVal));
  const lowerY = yScale(Math.max(avgAmount - 2 * stdAmount, 0));

  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="spending-chart">
      {/* ±2σ band */}
      <rect x={PAD} y={upperY} width={W - PAD * 2} height={Math.max(lowerY - upperY, 1)}
        fill="rgba(99,102,241,0.08)" rx="4" />
      {/* Mean line */}
      <line x1={PAD} y1={avgY} x2={W - PAD} y2={avgY}
        stroke="#6366f1" strokeWidth="1.5" strokeDasharray="6 4" opacity="0.6" />
      {/* Spending polyline */}
      <polyline points={points} fill="none" stroke="#22d3ee" strokeWidth="2" strokeLinejoin="round" />
      {/* Data dots */}
      {amounts.map((v, i) => (
        <circle key={i} cx={PAD + i * xStep} cy={yScale(v)} r="3"
          fill={v > avgAmount + 2 * stdAmount ? '#ef4444' : '#22d3ee'}
          opacity="0.9" />
      ))}
      {/* Labels */}
      <text x={W - PAD + 4} y={avgY + 4} fill="#6366f1" fontSize="9" fontFamily="var(--font-mono)">μ</text>
      <text x={PAD} y={H - 6} fill="#64748b" fontSize="9" fontFamily="var(--font-mono)">1</text>
      <text x={PAD + (n - 1) * xStep} y={H - 6} fill="#64748b" fontSize="9" fontFamily="var(--font-mono)">{n}</text>
    </svg>
  );
}

/* ═══════════════════════════════════════════════════════
   INVESTIGATOR MODAL
   ═══════════════════════════════════════════════════════ */
function InvestigatorModal({ vpa, onClose }) {
  const [profile, setProfile] = useState(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    setLoading(true);
    fetch(`${API}/user/${encodeURIComponent(vpa)}/profile`)
      .then(r => r.json())
      .then(data => { setProfile(data); setLoading(false); })
      .catch(() => setLoading(false));
  }, [vpa]);

  return (
    <div className="modal-overlay" onClick={onClose}>
      <div className="modal modal--wide" onClick={e => e.stopPropagation()}>
        <div className="modal__header">
          <div className="modal__title">Fraud Investigator — {vpa}</div>
          <button className="modal__close" onClick={onClose}>×</button>
        </div>
        <div className="modal__body">
          {loading ? (
            <p className="explanation-placeholder" style={{ textAlign: 'center', padding: 30 }}>⏳ Loading profile...</p>
          ) : !profile?.exists ? (
            <p className="explanation-placeholder" style={{ textAlign: 'center', padding: 30 }}>No profile data found for this VPA.</p>
          ) : (
            <>
              {/* Stats row */}
              <div className="audit-summary">
                <div className="audit-stat">
                  <div className="audit-stat__value" style={{ color: 'var(--accent-cyan)' }}>{profile.txn_count}</div>
                  <div className="audit-stat__label">Transactions</div>
                </div>
                <div className="audit-stat">
                  <div className="audit-stat__value" style={{ color: 'var(--text-primary)' }}>₹{profile.avg_amount?.toLocaleString()}</div>
                  <div className="audit-stat__label">Avg Amount (μ)</div>
                </div>
                <div className="audit-stat">
                  <div className="audit-stat__value" style={{ color: 'var(--accent-purple)' }}>₹{profile.std_amount?.toLocaleString()}</div>
                  <div className="audit-stat__label">Std Dev (σ)</div>
                </div>
                <div className="audit-stat">
                  <div className="audit-stat__value" style={{ color: 'var(--accent-yellow)' }}>{profile.velocity}</div>
                  <div className="audit-stat__label">Velocity (60s)</div>
                </div>
              </div>

              {/* Spending curve */}
              <div style={{ marginBottom: 16 }}>
                <div className="form-label" style={{ marginBottom: 8 }}>Spending Curve (Last {profile.amount_history?.length || 0} Transactions)</div>
                <div style={{ background: 'var(--bg-primary)', border: '1px solid var(--border)', borderRadius: 'var(--radius-md)', padding: '12px 8px' }}>
                  <SpendingChart
                    amounts={profile.amount_history}
                    avgAmount={profile.avg_amount}
                    stdAmount={profile.std_amount}
                  />
                  <div style={{ display: 'flex', gap: 16, justifyContent: 'center', marginTop: 8 }}>
                    <span style={{ fontSize: 10, color: '#22d3ee', display: 'flex', alignItems: 'center', gap: 4 }}>
                      <span style={{ width: 8, height: 3, background: '#22d3ee', borderRadius: 2, display: 'inline-block' }} /> Amount
                    </span>
                    <span style={{ fontSize: 10, color: '#6366f1', display: 'flex', alignItems: 'center', gap: 4 }}>
                      <span style={{ width: 8, height: 1, background: '#6366f1', borderRadius: 2, display: 'inline-block', borderTop: '1px dashed #6366f1' }} /> Mean (μ)
                    </span>
                    <span style={{ fontSize: 10, color: 'rgba(99,102,241,0.4)', display: 'flex', alignItems: 'center', gap: 4 }}>
                      <span style={{ width: 8, height: 6, background: 'rgba(99,102,241,0.15)', borderRadius: 2, display: 'inline-block' }} /> ±2σ band
                    </span>
                    <span style={{ fontSize: 10, color: '#ef4444', display: 'flex', alignItems: 'center', gap: 4 }}>
                      <span style={{ width: 6, height: 6, background: '#ef4444', borderRadius: '50%', display: 'inline-block' }} /> Anomaly
                    </span>
                  </div>
                </div>
              </div>

              {/* Recent transactions from log */}
              {profile.recent_transactions?.length > 0 && (
                <>
                  <div className="form-label" style={{ marginBottom: 8 }}>Recent Session Activity</div>
                  <div className="audit-table-wrap" style={{ maxHeight: 180 }}>
                    <table className="audit-table">
                      <thead>
                        <tr><th>TXN ID</th><th>Amount</th><th>Hour</th><th>Risk</th><th>Decision</th></tr>
                      </thead>
                      <tbody>
                        {profile.recent_transactions.map((t, i) => (
                          <tr key={i}>
                            <td>{t.txn_id}</td>
                            <td>₹{t.amount?.toLocaleString()}</td>
                            <td>{t.hour_of_day}:00</td>
                            <td>{t.risk_score?.toFixed(4)}</td>
                            <td><span className={`decision-badge decision-badge--${(t.decision||'allow').toLowerCase()}`}>{t.decision}</span></td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </>
              )}
            </>
          )}
        </div>
        <div className="modal__footer">
          <button className="btn-cancel" onClick={onClose}>Close</button>
        </div>
      </div>
    </div>
  );
}

/* ═══════════════════════════════════════════════════════
   RISK GAUGE COMPONENT
   ═══════════════════════════════════════════════════════ */
function RiskGauge({ score, decision }) {
  const radius = 90;
  const cx = 140;
  const cy = 130;
  const startAngle = Math.PI;
  const endAngle = 2 * Math.PI;
  const totalArc = endAngle - startAngle;
  const circumference = radius * totalArc;
  const offset = circumference * (1 - score);

  const color = score < 0.45 ? '#10b981' : score < 0.75 ? '#f59e0b' : '#ef4444';

  const arcPath = (r) => {
    const x1 = cx + r * Math.cos(startAngle);
    const y1 = cy + r * Math.sin(startAngle);
    const x2 = cx + r * Math.cos(endAngle);
    const y2 = cy + r * Math.sin(endAngle);
    return `M ${x1} ${y1} A ${r} ${r} 0 0 1 ${x2} ${y2}`;
  };

  return (
    <div className="gauge-container">
      <svg className="gauge-svg" viewBox="0 0 280 180">
        <path d={arcPath(radius)} className="gauge-bg" strokeWidth="18" />
        <path
          d={arcPath(radius)}
          className="gauge-fill"
          stroke={color}
          strokeDasharray={circumference}
          strokeDashoffset={offset}
        />
        <text x={cx} y={cy - 5} className="gauge-score">{score.toFixed(2)}</text>
        <text x={cx} y={cy + 20} className="gauge-label">Risk Score</text>
      </svg>
      {decision && (
        <div className={`gauge-decision gauge-decision--${decision.toLowerCase()}`}>
          {decision === 'BLOCK' ? '' : decision === 'ALERT' ? '' : ''}
          {decision}
        </div>
      )}
    </div>
  );
}

/* ═══════════════════════════════════════════════════════
   LATENCY BAR COMPONENT
   ═══════════════════════════════════════════════════════ */
function LatencyBars({ latency }) {
  const bars = [
    { label: 'Feature Store', key: 'feature_store_ms', color: '#f472b6', max: 2 },
    { label: 'Rule Engine', key: 'rule_engine_ms', color: '#2563eb', max: 2 },
    { label: 'Feature Eng', key: 'feature_eng_ms', color: '#fbbf24', max: 2 },
    { label: 'IsolationForest', key: 'isolation_forest_ms', color: '#2563eb', max: 5 },
    { label: 'XGBoost', key: 'xgboost_ms', color: '#2563eb', max: 5 },
    { label: 'Total Sync', key: 'total_sync_ms', color: '#10b981', max: 10 },
  ];

  return (
    <div className="latency-bars">
      {bars.map(bar => {
        const val = latency?.[bar.key] ?? 0;
        const pct = Math.min((val / bar.max) * 100, 100);
        return (
          <div className="latency-row" key={bar.key}>
            <span className="latency-row__label">{bar.label}</span>
            <div className="latency-row__bar-bg">
              <div
                className="latency-row__bar-fill"
                style={{ width: `${pct}%`, background: bar.color }}
              />
            </div>
            <span className="latency-row__value" style={{ color: bar.color }}>
              {val.toFixed(1)}ms
            </span>
          </div>
        );
      })}
    </div>
  );
}

/* ═══════════════════════════════════════════════════════
   MAIN APP
   ═══════════════════════════════════════════════════════ */
export default function App() {
  const { messages, connected } = useWebSocket();
  const [transactions, setTransactions] = useState([]);
  const [selected, setSelected] = useState(null);
  const [metrics, setMetrics] = useState(null);
  const [loading, setLoading] = useState('');
  const [explanations, setExplanations] = useState({});
  const [simulating, setSimulating] = useState(false);
  const [showManualModal, setShowManualModal] = useState(false);
  const [showBulkModal, setShowBulkModal] = useState(false);
  const [language, setLanguage] = useState('english');
  const [investigateVpa, setInvestigateVpa] = useState(null);
  const [theme, setTheme] = useState('light');
  const [feedSearch, setFeedSearch] = useState('');
  const [feedFilter, setFeedFilter] = useState('all');
  const simRef = useRef(null);
  const feedRef = useRef(null);

  // Filtered transactions based on search + filter
  const filteredTransactions = transactions.filter(txn => {
    const matchesFilter = feedFilter === 'all' || (txn.decision || 'ALLOW').toUpperCase() === feedFilter;
    if (!matchesFilter) return false;
    if (!feedSearch) return true;
    const q = feedSearch.toLowerCase();
    return (txn.vpa || '').toLowerCase().includes(q)
      || (txn.txn_id || '').toLowerCase().includes(q)
      || String(txn.amount || '').includes(q);
  });

  // Auto-select first visible transaction when filter/search changes
  useEffect(() => {
    if (filteredTransactions.length > 0) {
      // Only update if the currently selected transaction is not in the filtered list
      const selectedStillVisible = selected && filteredTransactions.some(t => t.txn_id === selected.txn_id);
      if (!selectedStillVisible) {
        setSelected(filteredTransactions[0]);
      }
    } else {
      setSelected(null);
    }
  }, [feedFilter, feedSearch]);

  // Handle result from manual test modal — push into live feed
  const handleManualResult = useCallback((merged) => {
    setTransactions(prev => [merged, ...prev].slice(0, 100));
    setSelected(merged);
    fetch(`${API}/metrics`).then(r => r.json()).then(setMetrics).catch(() => { });
  }, []);

  // Fetch initial data
  useEffect(() => {
    fetch(`${API}/metrics`).then(r => r.json()).then(setMetrics).catch(() => { });
    fetch(`${API}/transactions`).then(r => r.json()).then(data => {
      setTransactions(data);
      if (data.length > 0) setSelected(data[0]);
    }).catch(() => { });
  }, []);

  // Handle WebSocket messages
  useEffect(() => {
    if (messages.length === 0) return;
    const msg = messages[0];

    if (msg.type === 'explanation_update') {
      setExplanations(prev => ({ ...prev, [msg.txn_id]: msg }));
      fetch(`${API}/metrics`).then(r => r.json()).then(setMetrics).catch(() => { });
    } else if (msg.type === 'override_update') {
      // Update existing transaction decision from WhatsApp or dashboard override
      setTransactions(prev => prev.map(t =>
        t.txn_id === msg.txn_id ? { ...t, decision: msg.new_decision, overridden: true } : t
      ));
      if (selected?.txn_id === msg.txn_id) {
        setSelected(prev => ({ ...prev, decision: msg.new_decision, overridden: true }));
      }
      fetch(`${API}/metrics`).then(r => r.json()).then(setMetrics).catch(() => { });
    } else if (msg.txn_id && msg.decision) {
      // Only add real transactions (must have a decision field)
      // Prevents explanation_update or other typed messages from being added as ghost entries
      setTransactions(prev => {
        if (prev.some(t => t.txn_id === msg.txn_id)) return prev;
        return [msg, ...prev].slice(0, 100);
      });
      setSelected(msg);
      fetch(`${API}/metrics`).then(r => r.json()).then(setMetrics).catch(() => { });
    }
  }, [messages]);

  // Auto-simulate: sends a random transaction every ~1s
  useEffect(() => {
    if (!simulating) { clearInterval(simRef.current); return; }
    const tick = async () => {
      const txnData = generateRandom();
      try {
        const res = await fetch(`${API}/transaction`, {
          method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(txnData),
        });
        const data = await res.json();
        const merged = { ...txnData, ...data, timestamp: Date.now() / 1000 };
        setTransactions(prev => [merged, ...prev].slice(0, 100));
        setSelected(merged);
        fetch(`${API}/metrics`).then(r => r.json()).then(setMetrics).catch(() => { });
      } catch (e) { console.error('Sim error:', e); }
    };
    tick(); // fire immediately
    simRef.current = setInterval(tick, 1200);
    return () => clearInterval(simRef.current);
  }, [simulating]);

  // Send a single demo transaction (randomized each click)
  const sendDemo = useCallback(async (type) => {
    setLoading(type);
    const txnData = GENERATORS[type]();
    try {
      const res = await fetch(`${API}/transaction`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(txnData),
      });
      const data = await res.json();
      const merged = { ...txnData, ...data, timestamp: Date.now() / 1000 };
      setTransactions(prev => [merged, ...prev].slice(0, 100));
      setSelected(merged);
      fetch(`${API}/metrics`).then(r => r.json()).then(setMetrics).catch(() => { });
    } catch (e) {
      console.error('API error:', e);
    }
    setLoading('');
  }, []);

  const liveStats = metrics?.live_stats || {};
  const modelMetrics = metrics?.model_metrics || {};
  const featureImportance = modelMetrics.feature_importance || {};
  const selectedExplanation = selected?.txn_id ? explanations[selected.txn_id] : null;

  return (
    <div className={`app ${theme === 'dark' ? 'theme-dark' : ''}`}>
      {/* ── TOP BAR ─────────────────────────────────── */}
      <header className="top-bar">
        <div className="top-bar__brand">
          <div className="top-bar__logo">Hz</div>
          <div>
            <div className="top-bar__title">144_Hz Copilot</div>
            <div className="top-bar__subtitle">UPI Fraud Detection System</div>
          </div>
        </div>

        <div className="top-bar__stats">
          <div className="stat-pill stat-pill--blue">
            <span className="stat-pill__value">{liveStats.total_transactions || 0}</span>
            <span className="stat-pill__label">Transactions</span>
          </div>
          <div className="stat-pill stat-pill--red">
            <span className="stat-pill__value">{liveStats.blocked || 0}</span>
            <span className="stat-pill__label">Blocked</span>
          </div>
          <div className="stat-pill stat-pill--green">
            <span className="stat-pill__value">
              ₹{((liveStats.amount_saved || 0) / 1000).toFixed(1)}K
            </span>
            <span className="stat-pill__label">Saved</span>
          </div>
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: 16 }}>
          <button
            className="theme-toggle"
            onClick={() => setTheme(t => t === 'light' ? 'dark' : 'light')}
            title="Toggle theme"
          >{theme === 'light' ? '☾' : '☀'}</button>
          <div className="top-bar__status">
            <div className={`status-dot`} style={{ background: connected ? '#059669' : '#dc2626' }} />
            {connected ? 'Live' : 'Reconnecting...'}
          </div>
        </div>
      </header>

      {/* ── MAIN CONTENT ───────────────────────────── */}
      <div className="main-content">
        {/* LEFT — Transaction Feed */}
        <div className="card feed">
          <div className="card__header">
            <span className="card__title">Live Feed</span>
            <span className="card__badge" style={{ background: 'var(--accent)', color: '#fff' }}>{filteredTransactions.length}/{transactions.length}</span>
          </div>
          <div className="feed__search">
            <input
              className="feed__search-input"
              type="text"
              placeholder="Search VPA, txn ID, amount..."
              value={feedSearch}
              onChange={e => setFeedSearch(e.target.value)}
            />
            <div className="feed__filters">
              {[['all', 'All'], ['BLOCK', 'Block'], ['ALERT', 'Alert'], ['ALLOW', 'Allow']].map(([val, label]) => (
                <button
                  key={val}
                  className={`feed__filter-chip ${feedFilter === val ? 'feed__filter-chip--active' : ''}`}
                  onClick={() => setFeedFilter(val)}
                >{label}</button>
              ))}
            </div>
          </div>
          <div className="feed__list" ref={feedRef}>
            {filteredTransactions.length === 0 && (
              <p className="explanation-placeholder" style={{ padding: '20px', textAlign: 'center' }}>
                {transactions.length === 0 ? 'No transactions yet. Use the demo buttons below.' : 'No transactions match your search.'}
              </p>
            )}
            {filteredTransactions.map((txn, i) => {
              const dec = (txn.decision || 'ALLOW').toLowerCase();
              const isSelected = selected?.txn_id === txn.txn_id;
              return (
                <div
                  key={txn.txn_id || i}
                  className={`txn-row ${isSelected ? 'txn-row--selected' : ''}`}
                  onClick={() => setSelected(txn)}
                >
                  <div className={`txn-row__dot txn-row__dot--${dec}`} />
                  <div className="txn-row__info">
                    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'baseline' }}>
                      <span className="txn-row__vpa txn-row__vpa--link"
                        onClick={e => { e.stopPropagation(); setInvestigateVpa(txn.vpa); }}
                        title="Click to investigate"
                      >{txn.vpa || 'unknown'}</span>
                      <span className="txn-row__amount">₹{(txn.amount || 0).toLocaleString()}</span>
                    </div>
                    <div style={{ display: 'flex', justifyContent: 'space-between', marginTop: 2 }}>
                      <span className="txn-row__meta">{txn.txn_id?.slice(0,8)} · {(txn.risk_score || 0).toFixed(2)}</span>
                      <span className="txn-row__latency">{(txn.latency?.total_sync_ms || 0).toFixed(1)}ms</span>
                    </div>
                  </div>
                </div>
              );
            })}
          </div>
        </div>

        {/* CENTER — Gauge + Latency */}
        <div className="center-panel">
          <div className="card card--glow-blue" style={{ flex: 1, display: 'flex', flexDirection: 'column' }}>
            <div className="card__header">
              <span className="card__title">Risk Analysis</span>
              {selected?.short_circuit && (
                <span className="card__badge card__badge--red">SHORT-CIRCUIT</span>
              )}
            </div>
            <div className="card__body" style={{ flex: 1, display: 'flex', flexDirection: 'column', justifyContent: 'center' }}>
              <RiskGauge
                score={selected?.risk_score || 0}
                decision={selected?.decision}
              />
            </div>
          </div>

          <div className="card latency-panel">
            <div className="card__header">
              <span className="card__title">Latency Breakdown</span>
              <span className="card__badge card__badge--green">
                {(selected?.latency?.total_sync_ms || 0).toFixed(1)}ms
              </span>
            </div>
            <div className="card__body">
              <LatencyBars latency={selected?.latency} />
            </div>
          </div>
        </div>

        {/* RIGHT — Explanation + Metrics */}
        <div className="right-panel">
          <div className="card explanation-card">
            <div className="card__header">
              <span className="card__title">LLM Explanation</span>
              <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                {selectedExplanation?.llm_source && (
                  <span className="explanation-source">
                    via {selectedExplanation.llm_source} · {selectedExplanation.llm_latency_ms}ms
                  </span>
                )}
                <div className="lang-toggle">
                  <button
                    className={`lang-toggle__btn ${language === 'english' ? 'lang-toggle__btn--active' : ''}`}
                    onClick={() => setLanguage('english')}
                  >EN</button>
                  <button
                    className={`lang-toggle__btn ${language === 'hindi' ? 'lang-toggle__btn--active' : ''}`}
                    onClick={() => setLanguage('hindi')}
                  >हिंदी</button>
                </div>
              </div>
            </div>
            <div className="card__body">
              {(() => {
                const exp = selectedExplanation?.explanation || selected?.explanation;
                if (!exp || exp === 'Generating...') {
                  if (selected?.decision === 'ALLOW') {
                    return <p className="explanation-placeholder">Transaction allowed — no explanation needed.</p>;
                  } else if (selected) {
                    return <p className="explanation-placeholder">⏳ Generating explanation...</p>;
                  } else {
                    return <p className="explanation-placeholder">Select a transaction to see the explanation.</p>;
                  }
                }
                // Bilingual dict from backend
                if (typeof exp === 'object' && exp.english) {
                  return <p className="explanation-text">{exp[language] || exp.english}</p>;
                }
                // Legacy string fallback
                return <p className="explanation-text">{exp}</p>;
              })()}
            </div>
          </div>

          <div className="card" style={{ flex: 1, overflow: 'hidden', display: 'flex', flexDirection: 'column' }}>
            <div className="card__header">
              <span className="card__title">Model Performance</span>
            </div>
            <div className="card__body" style={{ flex: 1, overflow: 'auto' }}>
              <div className="metrics-grid">
                <div className="metric-card">
                  <div className="metric-card__value">
                    {((modelMetrics.precision || 0) * 100).toFixed(1)}%
                  </div>
                  <div className="metric-card__label">Precision</div>
                </div>
                <div className="metric-card">
                  <div className="metric-card__value">
                    {((modelMetrics.recall || 0) * 100).toFixed(1)}%
                  </div>
                  <div className="metric-card__label">Recall</div>
                </div>
                <div className="metric-card">
                  <div className="metric-card__value">
                    {((modelMetrics.f1_score || 0) * 100).toFixed(1)}%
                  </div>
                  <div className="metric-card__label">F1 Score</div>
                </div>
                <div className="metric-card">
                  <div className="metric-card__value">
                    {(modelMetrics.auc_roc || 0).toFixed(4)}
                  </div>
                  <div className="metric-card__label">AUC-ROC</div>
                </div>
              </div>

              <div style={{ marginTop: 16 }}>
                <div className="card__title" style={{ marginBottom: 10, fontSize: 11 }}>
                  Feature Importance
                </div>
                {Object.entries(featureImportance).map(([feat, val]) => (
                  <div className="feature-bar" key={feat}>
                    <span className="feature-bar__label">{feat}</span>
                    <div className="feature-bar__track">
                      <div
                        className="feature-bar__fill"
                        style={{ width: `${(val / Math.max(...Object.values(featureImportance), 0.01)) * 100}%` }}
                      />
                    </div>
                    <span className="feature-bar__val">{(val * 100).toFixed(1)}%</span>
                  </div>
                ))}
              </div>

              {modelMetrics.confusion_matrix && (
                <div style={{ marginTop: 16 }}>
                  <div className="card__title" style={{ marginBottom: 10, fontSize: 11 }}>
                    Confusion Matrix
                  </div>
                  <div style={{
                    display: 'grid', gridTemplateColumns: '80px 1fr 1fr', gap: 4,
                    fontFamily: 'var(--font-mono)', fontSize: 12, textAlign: 'center'
                  }}>
                    <div />
                    <div style={{ color: 'var(--text-muted)', padding: 6 }}>Pred: OK</div>
                    <div style={{ color: 'var(--text-muted)', padding: 6 }}>Pred: Fraud</div>

                    <div style={{ color: 'var(--text-muted)', padding: 6, textAlign: 'right' }}>Actual: OK</div>
                    <div style={{
                      background: '#ecfdf5', padding: 10, borderRadius: 8,
                      color: 'var(--accent-green)', fontWeight: 700
                    }}>
                      {modelMetrics.confusion_matrix.tn?.toLocaleString()}
                    </div>
                    <div style={{
                      background: '#fef2f2', padding: 10, borderRadius: 8,
                      color: 'var(--text-muted)'
                    }}>
                      {modelMetrics.confusion_matrix.fp}
                    </div>

                    <div style={{ color: 'var(--text-muted)', padding: 6, textAlign: 'right' }}>Actual: Fraud</div>
                    <div style={{
                      background: '#fef2f2', padding: 10, borderRadius: 8,
                      color: 'var(--text-muted)'
                    }}>
                      {modelMetrics.confusion_matrix.fn}
                    </div>
                    <div style={{
                      background: '#eff6ff', padding: 10, borderRadius: 8,
                      color: 'var(--accent-blue)', fontWeight: 700
                    }}>
                      {modelMetrics.confusion_matrix.tp}
                    </div>
                  </div>
                </div>
              )}
            </div>
          </div>
        </div>
      </div>

      {/* ── DEMO CONTROLS ─────────────────────────── */}
      <footer className="demo-bar">
        <span className="demo-bar__label">Simulation</span>
        <button
          className={`demo-btn ${simulating ? 'demo-btn--sim' : 'demo-btn--sim'}`}
          onClick={() => setSimulating(s => !s)}
        >
          {simulating ? 'Stop Simulation' : 'Auto-Simulate'}
        </button>
        <div style={{ width: 1, height: 24, background: '#e5e7eb', margin: '0 4px' }} />
        <button
          className={`demo-btn demo-btn--green ${loading === 'normal' ? 'demo-btn--loading' : ''}`}
          onClick={() => sendDemo('normal')}
        >
          Normal Txn
        </button>
        <button
          className={`demo-btn demo-btn--yellow ${loading === 'suspicious' ? 'demo-btn--loading' : ''}`}
          onClick={() => sendDemo('suspicious')}
        >
          Suspicious
        </button>
        <button
          className={`demo-btn demo-btn--red ${loading === 'fraud' ? 'demo-btn--loading' : ''}`}
          onClick={() => sendDemo('fraud')}
        >
          Blacklisted VPA
        </button>
        <div style={{ width: 1, height: 24, background: '#e5e7eb', margin: '0 4px' }} />
        <span className="demo-bar__label">Testing</span>
        <button className="demo-btn" onClick={() => setShowManualModal(true)}>
          Manual Test
        </button>
        <button className="demo-btn" onClick={() => setShowBulkModal(true)}>
          Bulk Audit
        </button>
      </footer>

      {/* ── MODALS ─────────────────────────────────── */}
      {showManualModal && (
        <ManualTestModal
          onClose={() => setShowManualModal(false)}
          onResult={handleManualResult}
        />
      )}
      {showBulkModal && (
        <BulkAuditModal onClose={() => setShowBulkModal(false)} />
      )}
      {investigateVpa && (
        <InvestigatorModal vpa={investigateVpa} onClose={() => setInvestigateVpa(null)} />
      )}
    </div>
  );
}

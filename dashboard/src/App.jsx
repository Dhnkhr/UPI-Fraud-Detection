import { useState, useEffect, useCallback, useRef } from 'react';
import './index.css';
import useWebSocket from './hooks/useWebSocket';

const API = 'http://localhost:8000';

/* ═══════════════════════════════════════════════════════
   RANDOMIZED TRANSACTION GENERATORS
   ═══════════════════════════════════════════════════════ */
const FIRST = ['rahul', 'priya', 'amit', 'sneha', 'vikram', 'anita', 'karan', 'pooja', 'arjun', 'meera', 'ravi', 'neha', 'suresh', 'divya', 'mohit', 'kavita', 'deepak', 'swati', 'nikhil', 'jaya'];
const LAST = ['kumar', 'sharma', 'patel', 'singh', 'gupta', 'verma', 'joshi', 'reddy', 'nair', 'mehta', 'das', 'rao', 'mishra', 'iyer', 'shah', 'pandey', 'jain', 'agarwal', 'bhat', 'chauhan'];
const DOMAINS = ['ybl', 'paytm', 'oksbi', 'axl', 'ibl', 'apl', 'fbl'];
const BLACKLIST = ['fraud.user@ybl', 'scam.king@paytm', 'fake.merchant@oksbi', 'block.this@axl', 'stolen.id@ibl'];

const pick = (arr) => arr[Math.floor(Math.random() * arr.length)];
const rand = (min, max) => Math.floor(Math.random() * (max - min + 1)) + min;
const randFloat = (min, max) => +(Math.random() * (max - min) + min).toFixed(2);

function randomVPA() {
  return `${pick(FIRST)}.${pick(LAST)}@${pick(DOMAINS)}`;
}

function generateNormal() {
  return {
    vpa: randomVPA(),
    amount: pick([randFloat(50, 500), randFloat(100, 2000), randFloat(200, 5000), randFloat(10, 800)]),
    hour_of_day: rand(8, 22),
    day_of_week: rand(0, 6),
    is_new_vpa: Math.random() < 0.1 ? 1 : 0,
    // txn_velocity & device_change computed by Feature Store
    location_mismatch: 0,
    vpa_age_days: rand(90, 1800),
    receiver_txn_count: rand(10, 500),
  };
}

function generateSuspicious() {
  const pattern = pick(['night_high', 'velocity', 'device_loc', 'new_big']);
  const base = {
    vpa: randomVPA(),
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
    // txn_velocity & device_change computed by Feature Store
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
          {decision === 'BLOCK' ? '🛑 ' : decision === 'ALERT' ? '⚠️ ' : '✅ '}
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
    { label: 'Rule Engine', key: 'rule_engine_ms', color: '#22d3ee', max: 10 },
    { label: 'IsolationForest', key: 'isolation_forest_ms', color: '#a855f7', max: 20 },
    { label: 'XGBoost', key: 'xgboost_ms', color: '#6366f1', max: 20 },
    { label: 'Total Sync', key: 'total_sync_ms', color: '#10b981', max: 50 },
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
  const simRef = useRef(null);
  const feedRef = useRef(null);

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
    } else if (msg.txn_id) {
      setTransactions(prev => [msg, ...prev].slice(0, 100));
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
    <div className="app">
      {/* ── TOP BAR ─────────────────────────────────── */}
      <header className="top-bar">
        <div className="top-bar__brand">
          <div className="top-bar__logo">🛡️</div>
          <div>
            <div className="top-bar__title">144_Hz Copilot</div>
            <div className="top-bar__subtitle">UPI Fraud Detection System</div>
          </div>
        </div>

        <div className="top-bar__stats">
          <div className="stat-pill">
            <span className="stat-pill__icon">📊</span>
            <span className="stat-pill__value">{liveStats.total_transactions || 0}</span>
            <span className="stat-pill__label">Transactions</span>
          </div>
          <div className="stat-pill">
            <span className="stat-pill__icon">🛑</span>
            <span className="stat-pill__value text-red">{liveStats.blocked || 0}</span>
            <span className="stat-pill__label">Blocked</span>
          </div>
          <div className="stat-pill">
            <span className="stat-pill__icon">💰</span>
            <span className="stat-pill__value text-green">
              ₹{((liveStats.amount_saved || 0) / 1000).toFixed(1)}K
            </span>
            <span className="stat-pill__label">Saved</span>
          </div>
        </div>

        <div className="top-bar__status">
          <div className={`status-dot`} style={{ background: connected ? '#10b981' : '#ef4444' }} />
          {connected ? 'Live' : 'Reconnecting...'}
        </div>
      </header>

      {/* ── MAIN CONTENT ───────────────────────────── */}
      <div className="main-content">
        {/* LEFT — Transaction Feed */}
        <div className="card feed">
          <div className="card__header">
            <span className="card__title">Live Feed</span>
            <span className="card__badge card__badge--green">{transactions.length}</span>
          </div>
          <div className="feed__list" ref={feedRef}>
            {transactions.length === 0 && (
              <p className="explanation-placeholder" style={{ padding: '20px', textAlign: 'center' }}>
                No transactions yet. Use the demo buttons below.
              </p>
            )}
            {transactions.map((txn, i) => {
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
                    <div className="txn-row__vpa">{txn.vpa || 'unknown'}</div>
                    <div className="txn-row__meta">
                      {txn.txn_id} · {(txn.risk_score || 0).toFixed(2)}
                    </div>
                  </div>
                  <div style={{ textAlign: 'right' }}>
                    <div className="txn-row__amount">₹{(txn.amount || 0).toLocaleString()}</div>
                    <div className="txn-row__latency">
                      {(txn.latency?.total_sync_ms || 0).toFixed(1)}ms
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
                <span className="card__badge card__badge--red">⚡ SHORT-CIRCUIT</span>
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
              {selectedExplanation?.llm_source && (
                <span className="explanation-source">
                  via {selectedExplanation.llm_source} · {selectedExplanation.llm_latency_ms}ms
                </span>
              )}
            </div>
            <div className="card__body">
              {selectedExplanation?.explanation ? (
                <p className="explanation-text">{selectedExplanation.explanation}</p>
              ) : selected?.explanation && selected.explanation !== 'Generating...' ? (
                <p className="explanation-text">{selected.explanation}</p>
              ) : selected?.decision === 'ALLOW' ? (
                <p className="explanation-placeholder">Transaction allowed — no explanation needed.</p>
              ) : selected ? (
                <p className="explanation-placeholder">⏳ Generating Hinglish explanation...</p>
              ) : (
                <p className="explanation-placeholder">Select a transaction to see the explanation.</p>
              )}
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
                      background: 'rgba(16,185,129,0.1)', padding: 10, borderRadius: 8,
                      color: 'var(--accent-green)', fontWeight: 700
                    }}>
                      {modelMetrics.confusion_matrix.tn?.toLocaleString()}
                    </div>
                    <div style={{
                      background: 'rgba(239,68,68,0.05)', padding: 10, borderRadius: 8,
                      color: 'var(--text-muted)'
                    }}>
                      {modelMetrics.confusion_matrix.fp}
                    </div>

                    <div style={{ color: 'var(--text-muted)', padding: 6, textAlign: 'right' }}>Actual: Fraud</div>
                    <div style={{
                      background: 'rgba(239,68,68,0.05)', padding: 10, borderRadius: 8,
                      color: 'var(--text-muted)'
                    }}>
                      {modelMetrics.confusion_matrix.fn}
                    </div>
                    <div style={{
                      background: 'rgba(99,102,241,0.15)', padding: 10, borderRadius: 8,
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
        <span className="demo-bar__label">Demo</span>
        <button
          className={`demo-btn ${simulating ? 'demo-btn--active' : ''}`}
          onClick={() => setSimulating(s => !s)}
          style={simulating ? { background: 'rgba(99,102,241,0.2)', borderColor: '#6366f1' } : {}}
        >
          {simulating ? '⏸ Stop Simulation' : '▶ Auto-Simulate'}
        </button>
        <div style={{ width: 1, height: 24, background: 'var(--border)', margin: '0 4px' }} />
        <button
          className={`demo-btn demo-btn--green ${loading === 'normal' ? 'demo-btn--loading' : ''}`}
          onClick={() => sendDemo('normal')}
        >
          ✅ Normal Txn
        </button>
        <button
          className={`demo-btn demo-btn--yellow ${loading === 'suspicious' ? 'demo-btn--loading' : ''}`}
          onClick={() => sendDemo('suspicious')}
        >
          ⚠️ Suspicious
        </button>
        <button
          className={`demo-btn demo-btn--red ${loading === 'fraud' ? 'demo-btn--loading' : ''}`}
          onClick={() => sendDemo('fraud')}
        >
          🛑 Blacklisted VPA
        </button>
      </footer>
    </div>
  );
}

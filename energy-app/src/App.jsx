import { useState, useEffect, useRef, useCallback } from "react";

// ─── Design Tokens ───────────────────────────────────────────────
const C = {
  bg0: "#020510",
  bg1: "#05091c",
  bg2: "#080e28",
  bg3: "#0d1535",
  accent: "#00f5c4",       // neon cyan
  accentB: "#3b82f6",      // electric blue
  accentP: "#a855f7",      // plasma purple
  gold: "#fbbf24",
  red: "#f87171",
  green: "#34d399",
  text: "#e2e8f0",
  textMuted: "#94a3b8",
  textDim: "#475569",
  border: "rgba(0,245,196,0.12)",
  borderB: "rgba(59,130,246,0.2)",
  glass: "rgba(5,9,28,0.88)",
};

// ─── Mock Data ────────────────────────────────────────────────────
const REGIONS = ["Northeast", "Southeast", "Midwest", "Southwest", "Northwest"];
const MODELS  = ["LSTM", "GRU", "Bi-LSTM", "XGBoost", "Prophet", "Ensemble"];

function generateHourly(base = 4200, noise = 400, hours = 48) {
  return Array.from({ length: hours }, (_, i) => {
    const hour  = i % 24;
    const peak  = hour >= 8 && hour <= 20 ? 1 : 0.6;
    const trend = Math.sin((i / hours) * Math.PI) * 300;
    return Math.round(base * peak + trend + (Math.random() - 0.5) * noise);
  });
}

const ACTUAL_48H  = generateHourly(4200, 380, 48);
const FORECAST_48 = ACTUAL_48H.map((v, i) =>
  i < 24 ? null : Math.round(v * (0.97 + Math.random() * 0.06))
);
const LOWER_48 = FORECAST_48.map(v => (v ? Math.round(v * 0.94) : null));
const UPPER_48 = FORECAST_48.map(v => (v ? Math.round(v * 1.06) : null));

const HOURS_LABELS = Array.from({ length: 48 }, (_, i) => {
  const h = i % 24;
  const day = i < 24 ? "Today" : "Tomorrow";
  return `${day} ${String(h).padStart(2, "0")}:00`;
});

const WEEKLY_LABELS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"];
const WEEKLY_ACTUAL = [41200, 43800, 46100, 44700, 47900, 38200, 35600];
const WEEKLY_PRED   = [40800, 44200, 45700, 45100, 48300, 37900, 35200];

const SHAP_FEATURES = [
  { name: "Temperature",    value: 0.38, sign: 1 },
  { name: "Hour of Day",    value: 0.27, sign: 1 },
  { name: "Day of Week",    value: 0.18, sign: -1 },
  { name: "Humidity",       value: 0.12, sign: 1 },
  { name: "Holiday Flag",   value: 0.09, sign: -1 },
  { name: "Wind Speed",     value: 0.07, sign: -1 },
  { name: "Lagged Demand",  value: 0.32, sign: 1 },
  { name: "Seasonal Index", value: 0.22, sign: 1 },
];

const MODEL_METRICS = [
  { name: "LSTM",     mae: 142, rmse: 198, mape: 3.2, r2: 0.967, color: C.accent  },
  { name: "GRU",      mae: 156, rmse: 211, mape: 3.5, r2: 0.961, color: C.accentB },
  { name: "Bi-LSTM",  mae: 138, rmse: 192, mape: 3.1, r2: 0.969, color: C.accentP },
  { name: "XGBoost",  mae: 174, rmse: 234, mape: 3.9, r2: 0.952, color: C.gold    },
  { name: "Prophet",  mae: 210, rmse: 281, mape: 4.8, r2: 0.938, color: "#f472b6" },
  { name: "Ensemble", mae: 129, rmse: 183, mape: 2.9, r2: 0.973, color: C.green   },
];

const HEATMAP_DATA = Array.from({ length: 7 }, (_, day) =>
  Array.from({ length: 24 }, (_, hr) => {
    const peak = hr >= 9 && hr <= 20 ? 1 : 0.45;
    const wknd = day >= 5 ? 0.75 : 1;
    return Math.round(3200 + 2400 * peak * wknd + (Math.random() - 0.5) * 400);
  })
);

// ─── Utility ──────────────────────────────────────────────────────
function fmt(n) {
  if (n >= 1000) return (n / 1000).toFixed(1) + "k";
  return n.toString();
}
function lerp(a, b, t) { return a + (b - a) * t; }
function clamp(v, lo, hi) { return Math.max(lo, Math.min(hi, v)); }

// ─── Star / Particle Canvas ───────────────────────────────────────
function ParticleField() {
  const ref = useRef(null);
  useEffect(() => {
    const canvas = ref.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    const resize = () => { canvas.width = window.innerWidth; canvas.height = window.innerHeight; };
    resize();
    window.addEventListener("resize", resize);

    const particles = Array.from({ length: 200 }, () => ({
      x: Math.random() * canvas.width,
      y: Math.random() * canvas.height,
      r: Math.random() * 1.4 + 0.3,
      alpha: Math.random() * 0.7 + 0.15,
      dx: (Math.random() - 0.5) * 0.3,
      dy: -Math.random() * 0.4 - 0.1,
      phase: Math.random() * Math.PI * 2,
    }));

    let t = 0, raf;
    function draw() {
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      particles.forEach(p => {
        p.x += p.dx; p.y += p.dy;
        if (p.y < -4) { p.y = canvas.height + 4; p.x = Math.random() * canvas.width; }
        if (p.x < -4) p.x = canvas.width + 4;
        if (p.x > canvas.width + 4) p.x = -4;
        const a = p.alpha * (0.5 + 0.5 * Math.sin(t * 0.012 + p.phase));
        ctx.beginPath();
        ctx.arc(p.x, p.y, p.r, 0, Math.PI * 2);
        ctx.fillStyle = `rgba(0,245,196,${a * 0.6})`;
        ctx.fill();
      });
      t++;
      raf = requestAnimationFrame(draw);
    }
    draw();
    return () => { cancelAnimationFrame(raf); window.removeEventListener("resize", resize); };
  }, []);
  return (
    <canvas ref={ref} style={{
      position: "fixed", inset: 0, width: "100%", height: "100%",
      pointerEvents: "none", zIndex: 0,
    }} />
  );
}

// ─── Electric Grid SVG ────────────────────────────────────────────
function ElectricGrid() {
  return (
    <svg
      width="100%" height="120"
      viewBox="0 0 900 120"
      style={{ position: "absolute", bottom: 0, left: 0, opacity: 0.3 }}
      preserveAspectRatio="none"
    >
      {Array.from({ length: 10 }, (_, i) => (
        <line key={`v${i}`} x1={i * 100} y1="0" x2={i * 100} y2="120"
          stroke={C.accent} strokeWidth="0.4" strokeOpacity="0.5" />
      ))}
      {Array.from({ length: 5 }, (_, i) => (
        <line key={`h${i}`} x1="0" y1={i * 30} x2="900" y2={i * 30}
          stroke={C.accent} strokeWidth="0.4" strokeOpacity="0.3" />
      ))}
      {/* Demand wave */}
      <polyline
        points={ACTUAL_48H.slice(0, 24).map((v, i) =>
          `${i * 37.5},${120 - ((v - 2500) / 2500) * 110}`
        ).join(" ")}
        fill="none" stroke={C.accent} strokeWidth="2"
        strokeOpacity="0.8"
      />
    </svg>
  );
}

// ─── Glass Card ───────────────────────────────────────────────────
function Card({ children, style = {}, glow, onClick, hover }) {
  const [h, setH] = useState(false);
  const glowColor = glow === "cyan" ? C.accent : glow === "blue" ? C.accentB : glow === "purple" ? C.accentP : null;
  return (
    <div
      onClick={onClick}
      onMouseEnter={() => hover && setH(true)}
      onMouseLeave={() => hover && setH(false)}
      style={{
        background: C.glass,
        border: `1px solid ${h ? (glowColor || C.accent) + "55" : C.border}`,
        borderRadius: 16,
        backdropFilter: "blur(18px)",
        boxShadow: h || glow
          ? `0 0 24px ${(glowColor || C.accent)}18, 0 4px 24px rgba(0,0,0,0.5)`
          : "0 4px 24px rgba(0,0,0,0.4)",
        transition: "all 0.3s",
        transform: h ? "translateY(-2px)" : "none",
        ...style,
      }}
    >
      {children}
    </div>
  );
}

// ─── Neon text ────────────────────────────────────────────────────
function Neon({ children, color = C.accent, size = 14, weight = 700, mono, style = {} }) {
  return (
    <span style={{
      color,
      fontSize: size,
      fontWeight: weight,
      textShadow: `0 0 16px ${color}70`,
      fontFamily: mono ? "'Courier New', monospace" : "inherit",
      ...style,
    }}>
      {children}
    </span>
  );
}

// ─── Animated Counter ─────────────────────────────────────────────
function Counter({ target, unit = "", decimals = 0, color = C.accent, size = 28 }) {
  const [val, setVal] = useState(0);
  useEffect(() => {
    let i = 0;
    const steps = 50;
    const timer = setInterval(() => {
      i++;
      setVal(+(target * (i / steps)).toFixed(decimals));
      if (i >= steps) clearInterval(timer);
    }, 18);
    return () => clearInterval(timer);
  }, [target]);
  return <Neon color={color} size={size} mono>{val.toLocaleString()}{unit}</Neon>;
}

// ─── KPI Card ─────────────────────────────────────────────────────
function KPI({ label, value, unit, icon, color = C.accent, sub, trend }) {
  return (
    <Card glow="cyan" hover style={{ padding: "18px 20px", flex: 1, minWidth: 130 }}>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", marginBottom: 8 }}>
        <span style={{ color: C.textDim, fontSize: 10, fontWeight: 700, letterSpacing: 1.2, textTransform: "uppercase" }}>{label}</span>
        <span style={{ fontSize: 20, opacity: 0.7 }}>{icon}</span>
      </div>
      <div style={{ display: "flex", alignItems: "baseline", gap: 4 }}>
        <Counter target={typeof value === "number" ? value : parseFloat(value)} unit={unit || ""} decimals={value % 1 !== 0 ? 1 : 0} color={color} size={26} />
      </div>
      {sub && <div style={{ color: C.textDim, fontSize: 11, marginTop: 4 }}>{sub}</div>}
      {trend !== undefined && (
        <div style={{ color: trend >= 0 ? C.green : C.red, fontSize: 11, marginTop: 4, fontWeight: 600 }}>
          {trend >= 0 ? "▲" : "▼"} {Math.abs(trend)}% vs yesterday
        </div>
      )}
    </Card>
  );
}

// ─── Sparkline ────────────────────────────────────────────────────
function Sparkline({ data, color = C.accent, height = 48, width = "100%" }) {
  const min = Math.min(...data), max = Math.max(...data);
  const pts = data.map((v, i) => {
    const x = (i / (data.length - 1)) * 100;
    const y = 100 - ((v - min) / (max - min || 1)) * 90 - 5;
    return `${x},${y}`;
  });
  return (
    <svg viewBox="0 0 100 100" preserveAspectRatio="none" width={width} height={height} style={{ display: "block" }}>
      <polyline points={pts.join(" ")} fill="none" stroke={color} strokeWidth="2" vectorEffect="non-scaling-stroke" />
      <polyline points={`0,100 ${pts.join(" ")} 100,100`} fill={color} fillOpacity="0.08" stroke="none" />
    </svg>
  );
}

// ─── Line Chart ───────────────────────────────────────────────────
function LineChart({ actual, forecast, lower, upper, labels, height = 200 }) {
  const allData = [...actual, ...forecast.filter(Boolean)];
  const min = Math.min(...allData, ...(lower.filter(Boolean) || []));
  const max = Math.max(...allData, ...(upper.filter(Boolean) || []));
  const range = max - min || 1;
  const n = actual.length;
  const W = 100, H = 100;

  const toX = i => (i / (n - 1)) * W;
  const toY = v => H - ((v - min) / range) * (H * 0.85) - H * 0.075;

  const actualPts = actual.map((v, i) => `${toX(i)},${toY(v)}`).join(" ");

  const fPoints = forecast.map((v, i) => (v !== null ? `${toX(i)},${toY(v)}` : null)).filter(Boolean);
  const fStart  = forecast.findIndex(v => v !== null);

  const bandPts = lower
    .map((v, i) => (v !== null ? `${toX(i)},${toY(v)}` : null))
    .filter(Boolean)
    .join(" ") +
    " " +
    upper
      .map((v, i) => (v !== null ? `${toX(i)},${toY(v)}` : null))
      .filter(Boolean)
      .reverse()
      .join(" ");

  return (
    <svg viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none" width="100%" height={height} style={{ display: "block", overflow: "visible" }}>
      {/* Grid */}
      {[0.25, 0.5, 0.75, 1].map(t => (
        <line key={t} x1="0" y1={toY(min + range * t)} x2={W} y2={toY(min + range * t)}
          stroke="rgba(255,255,255,0.05)" strokeWidth="0.5" vectorEffect="non-scaling-stroke" />
      ))}
      {/* Confidence band */}
      {lower.some(Boolean) && (
        <polygon points={bandPts} fill={C.accentB} fillOpacity="0.1" stroke="none" />
      )}
      {/* Actual line */}
      <polyline points={actualPts} fill="none" stroke={C.accent} strokeWidth="1.5" vectorEffect="non-scaling-stroke" />
      {/* Forecast line */}
      {fPoints.length > 0 && (
        <>
          <line x1={toX(fStart)} y1="0" x2={toX(fStart)} y2={H}
            stroke={C.accentB} strokeWidth="0.6" strokeDasharray="2 2" vectorEffect="non-scaling-stroke" strokeOpacity="0.5" />
          <polyline points={fPoints.join(" ")} fill="none" stroke={C.accentB}
            strokeWidth="1.5" strokeDasharray="3 2" vectorEffect="non-scaling-stroke" />
        </>
      )}
    </svg>
  );
}

// ─── Bar Chart ────────────────────────────────────────────────────
function BarChart({ labels, actual, predicted, height = 140 }) {
  const max = Math.max(...actual, ...predicted);
  return (
    <div style={{ display: "flex", alignItems: "flex-end", gap: 6, height }}>
      {labels.map((lbl, i) => {
        const aH = (actual[i] / max) * (height - 28);
        const pH = (predicted[i] / max) * (height - 28);
        return (
          <div key={lbl} style={{ flex: 1, display: "flex", flexDirection: "column", alignItems: "center", gap: 2, height: "100%" }}>
            <div style={{ flex: 1, display: "flex", alignItems: "flex-end", gap: 2, width: "100%" }}>
              <div title={`Actual: ${actual[i].toLocaleString()} MW`}
                style={{ flex: 1, height: aH, background: C.accent + "80", borderRadius: "3px 3px 0 0", minHeight: 2 }} />
              <div title={`Predicted: ${predicted[i].toLocaleString()} MW`}
                style={{ flex: 1, height: pH, background: C.accentB + "80", borderRadius: "3px 3px 0 0", minHeight: 2 }} />
            </div>
            <span style={{ color: C.textDim, fontSize: 9, fontWeight: 600 }}>{lbl}</span>
          </div>
        );
      })}
    </div>
  );
}

// ─── Heatmap ──────────────────────────────────────────────────────
function DemandHeatmap({ data }) {
  const flat = data.flat();
  const min = Math.min(...flat), max = Math.max(...flat);
  const days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"];

  function heatColor(v) {
    const t = (v - min) / (max - min);
    if (t < 0.33) return `rgba(0,180,255,${0.3 + t * 1.5})`;
    if (t < 0.66) return `rgba(0,245,196,${0.5 + t})`;
    return `rgba(251,191,36,${0.5 + t * 0.5})`;
  }

  return (
    <div style={{ overflowX: "auto" }}>
      <div style={{ display: "flex", gap: 2, marginBottom: 4 }}>
        <div style={{ width: 30 }} />
        {Array.from({ length: 24 }, (_, h) => (
          <div key={h} style={{ flex: 1, textAlign: "center", color: C.textDim, fontSize: 8, minWidth: 18 }}>
            {h % 6 === 0 ? `${h}h` : ""}
          </div>
        ))}
      </div>
      {data.map((row, d) => (
        <div key={d} style={{ display: "flex", gap: 2, marginBottom: 2 }}>
          <div style={{ width: 30, color: C.textDim, fontSize: 9, display: "flex", alignItems: "center" }}>{days[d]}</div>
          {row.map((v, h) => (
            <div
              key={h}
              title={`${days[d]} ${h}:00 — ${v.toLocaleString()} MW`}
              style={{
                flex: 1, height: 18, borderRadius: 2, background: heatColor(v), minWidth: 18,
                cursor: "default",
              }}
            />
          ))}
        </div>
      ))}
      {/* Legend */}
      <div style={{ display: "flex", alignItems: "center", gap: 6, marginTop: 8 }}>
        <span style={{ color: C.textDim, fontSize: 10 }}>Low</span>
        <div style={{ flex: 1, height: 6, borderRadius: 3, background: `linear-gradient(90deg, rgba(0,180,255,0.5), ${C.accent}, ${C.gold})` }} />
        <span style={{ color: C.textDim, fontSize: 10 }}>High</span>
      </div>
    </div>
  );
}

// ─── SHAP Bar ─────────────────────────────────────────────────────
function SHAPChart({ features }) {
  const max = Math.max(...features.map(f => f.value));
  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 9 }}>
      {[...features].sort((a, b) => b.value - a.value).map(f => {
        const color = f.sign > 0 ? C.accent : C.red;
        const pct = (f.value / max) * 100;
        return (
          <div key={f.name}>
            <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 3 }}>
              <span style={{ color: C.textMuted, fontSize: 12 }}>{f.name}</span>
              <span style={{ color, fontSize: 12, fontWeight: 700, fontFamily: "monospace" }}>
                {f.sign > 0 ? "+" : "−"}{f.value.toFixed(2)}
              </span>
            </div>
            <div style={{ height: 6, background: "rgba(255,255,255,0.06)", borderRadius: 3, overflow: "hidden" }}>
              <div style={{ height: "100%", width: `${pct}%`, background: color, borderRadius: 3, opacity: 0.85, transition: "width 1s ease" }} />
            </div>
          </div>
        );
      })}
    </div>
  );
}

// ─── Model Comparison Table ───────────────────────────────────────
function ModelTable({ metrics }) {
  const best = metrics.reduce((b, m) => m.r2 > b.r2 ? m : b, metrics[0]);
  return (
    <div style={{ overflowX: "auto" }}>
      <table style={{ width: "100%", borderCollapse: "collapse", fontSize: 12, fontFamily: "monospace" }}>
        <thead>
          <tr>
            {["Model", "MAE", "RMSE", "MAPE %", "R²"].map(h => (
              <th key={h} style={{ color: C.textDim, fontWeight: 600, textAlign: h === "Model" ? "left" : "right",
                padding: "6px 10px", borderBottom: `1px solid ${C.border}`, fontSize: 11, letterSpacing: 0.8 }}>
                {h}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {metrics.map(m => {
            const isBest = m.name === best.name;
            return (
              <tr key={m.name} style={{ background: isBest ? `${m.color}10` : "transparent" }}>
                <td style={{ padding: "7px 10px", borderBottom: `1px solid ${C.border}` }}>
                  <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                    <div style={{ width: 8, height: 8, borderRadius: 2, background: m.color }} />
                    <span style={{ color: isBest ? m.color : C.text, fontWeight: isBest ? 700 : 400 }}>{m.name}</span>
                    {isBest && <span style={{ fontSize: 9, color: m.color, border: `1px solid ${m.color}40`, padding: "1px 5px", borderRadius: 4 }}>BEST</span>}
                  </div>
                </td>
                {[m.mae, m.rmse, m.mape, m.r2].map((v, i) => (
                  <td key={i} style={{ padding: "7px 10px", textAlign: "right", borderBottom: `1px solid ${C.border}`,
                    color: isBest ? m.color : C.textMuted }}>
                    {i === 3 ? v.toFixed(3) : i === 2 ? v.toFixed(1) : v}
                  </td>
                ))}
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

// ─── Alert Badge ──────────────────────────────────────────────────
function Alert({ type, msg }) {
  const colors = { warning: C.gold, danger: C.red, info: C.accentB, success: C.green };
  const icons  = { warning: "⚡", danger: "🔴", info: "ℹ️", success: "✅" };
  const color  = colors[type] || C.accent;
  return (
    <div style={{
      display: "flex", alignItems: "center", gap: 10, padding: "10px 14px",
      background: `${color}12`, border: `1px solid ${color}35`, borderRadius: 10,
    }}>
      <span style={{ fontSize: 14 }}>{icons[type]}</span>
      <span style={{ color, fontSize: 12, fontWeight: 600 }}>{msg}</span>
    </div>
  );
}

// ─── Upload Zone ──────────────────────────────────────────────────
function UploadZone({ onUpload, status }) {
  const ref = useRef();
  const [drag, setDrag] = useState(false);
  const handle = f => {
    if (!f) return;
    onUpload(f.name);
  };
  return (
    <div
      onClick={() => !status && ref.current?.click()}
      onDragOver={e => { e.preventDefault(); setDrag(true); }}
      onDragLeave={() => setDrag(false)}
      onDrop={e => { e.preventDefault(); setDrag(false); handle(e.dataTransfer.files[0]); }}
      style={{
        border: `2px dashed ${drag ? C.accent : C.border}`,
        borderRadius: 14, padding: "36px 24px", textAlign: "center",
        cursor: status ? "default" : "pointer",
        background: drag ? `${C.accent}08` : "transparent",
        transition: "all 0.3s",
      }}
    >
      <input ref={ref} type="file" accept=".csv,.xlsx" style={{ display: "none" }}
        onChange={e => handle(e.target.files[0])} />
      <div style={{ fontSize: 36, marginBottom: 10 }}>⚡</div>
      <p style={{ color: C.text, fontWeight: 600, margin: "0 0 5px", fontSize: 14 }}>
        {status === "loading" ? "Training models…" : status === "done" ? "Dataset loaded & trained!" : "Upload Energy Dataset"}
      </p>
      <p style={{ color: C.textDim, fontSize: 12, margin: 0 }}>
        {status ? "" : "CSV or XLSX · PJM / UCI / ISO-NE format"}
      </p>
      {status === "loading" && (
        <div style={{ marginTop: 14, display: "flex", justifyContent: "center", gap: 6 }}>
          {[0, 1, 2].map(i => (
            <div key={i} style={{ width: 8, height: 8, borderRadius: "50%", background: C.accent,
              animation: `pulse 1s ${i * 0.2}s ease-in-out infinite` }} />
          ))}
        </div>
      )}
    </div>
  );
}

// ─── Navbar ───────────────────────────────────────────────────────
function Navbar({ tab, setTab }) {
  const TABS = [
    { id: "home",     icon: "🏠", label: "Overview"  },
    { id: "dash",     icon: "📊", label: "Dashboard" },
    { id: "forecast", icon: "🔮", label: "Forecast"  },
    { id: "xai",      icon: "🧠", label: "Explain AI"},
    { id: "models",   icon: "📐", label: "Models"    },
  ];
  return (
    <nav style={{
      position: "fixed", top: 0, left: 0, right: 0, zIndex: 100,
      background: "rgba(2,5,16,0.92)", backdropFilter: "blur(20px)",
      borderBottom: `1px solid ${C.border}`,
      display: "flex", alignItems: "center", justifyContent: "space-between",
      padding: "0 28px", height: 60,
    }}>
      {/* Brand */}
      <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
        <span style={{ fontSize: 22 }}>⚡</span>
        <div>
          <div style={{ color: C.accent, fontWeight: 800, fontSize: 14, letterSpacing: 0.5, textShadow: `0 0 12px ${C.accent}60` }}>
            GridAI
          </div>
          <div style={{ color: C.textDim, fontSize: 9, letterSpacing: 2, textTransform: "uppercase" }}>
            Energy Intelligence
          </div>
        </div>
      </div>

      {/* Tabs */}
      <div style={{ display: "flex", gap: 2 }}>
        {TABS.map(t => (
          <button key={t.id} onClick={() => setTab(t.id)} style={{
            padding: "6px 14px", borderRadius: 9, border: "none",
            background: tab === t.id ? `${C.accent}18` : "transparent",
            color: tab === t.id ? C.accent : C.textMuted,
            fontWeight: tab === t.id ? 700 : 400, fontSize: 12,
            cursor: "pointer", borderBottom: tab === t.id ? `2px solid ${C.accent}` : "2px solid transparent",
            display: "flex", alignItems: "center", gap: 5, transition: "all 0.2s",
          }}>
            <span style={{ fontSize: 13 }}>{t.icon}</span>{t.label}
          </button>
        ))}
      </div>

      {/* Live indicator */}
      <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
        <div style={{ width: 7, height: 7, borderRadius: "50%", background: C.green, boxShadow: `0 0 10px ${C.green}` }} />
        <span style={{ color: C.textDim, fontSize: 11 }}>LIVE · {new Date().toLocaleTimeString()}</span>
      </div>
    </nav>
  );
}

// ─── PAGE: Home ───────────────────────────────────────────────────
function HomePage({ setTab }) {
  return (
    <div style={{ minHeight: "100vh", display: "flex", flexDirection: "column", alignItems: "center",
      justifyContent: "center", padding: "80px 32px 48px", textAlign: "center", position: "relative", overflow: "hidden" }}>

      <ElectricGrid />

      <div style={{ position: "relative", zIndex: 1, maxWidth: 740 }}>
        <div style={{ marginBottom: 18 }}>
          <span style={{
            background: `${C.accent}18`, border: `1px solid ${C.accent}40`,
            color: C.accent, padding: "4px 14px", borderRadius: 20, fontSize: 11,
            fontWeight: 700, letterSpacing: 1, textTransform: "uppercase",
          }}>
            LSTM · GRU · XGBoost · Prophet · Ensemble
          </span>
        </div>

        <h1 style={{
          fontSize: "clamp(34px, 5.5vw, 70px)", fontWeight: 900, lineHeight: 1.1,
          margin: "0 0 20px", letterSpacing: -1.5,
          background: `linear-gradient(135deg, ${C.accent} 0%, ${C.accentB} 50%, ${C.accentP} 100%)`,
          WebkitBackgroundClip: "text", WebkitTextFillColor: "transparent",
        }}>
          Smart Electricity<br />Demand Prediction
        </h1>

        <p style={{ color: C.textMuted, fontSize: 16, lineHeight: 1.85, margin: "0 auto 38px", maxWidth: 560 }}>
          Enterprise-grade AI forecasting platform achieving{" "}
          <strong style={{ color: C.accent }}>97.3% accuracy</strong> on short &amp; long-term electricity demand
          prediction using deep learning and ensemble methods.
        </p>

        <div style={{ display: "flex", gap: 12, justifyContent: "center", flexWrap: "wrap" }}>
          <button onClick={() => setTab("dash")} style={{
            padding: "13px 30px", borderRadius: 12, border: "none",
            background: `linear-gradient(135deg, ${C.accent}, ${C.accentB})`,
            color: "#000", fontWeight: 800, fontSize: 13, cursor: "pointer",
          }}>
            ⚡ Live Dashboard
          </button>
          <button onClick={() => setTab("forecast")} style={{
            padding: "13px 30px", borderRadius: 12, border: `1px solid ${C.border}`,
            background: "transparent", color: C.text, fontWeight: 600, fontSize: 13, cursor: "pointer",
          }}>
            🔮 Forecast Now
          </button>
        </div>
      </div>

      {/* Stats row */}
      <div style={{ display: "flex", gap: 40, marginTop: 64, flexWrap: "wrap", justifyContent: "center", position: "relative", zIndex: 1 }}>
        {[
          { n: "97.3%",   label: "Model Accuracy"    },
          { n: "6",       label: "Forecasting Models" },
          { n: "47ms",    label: "Inference Latency"  },
          { n: "1.2 GW",  label: "Peak Load Tracked"  },
        ].map(({ n, label }) => (
          <div key={label} style={{ textAlign: "center" }}>
            <Neon size={26} weight={800} mono>{n}</Neon>
            <div style={{ color: C.textDim, fontSize: 12, marginTop: 3 }}>{label}</div>
          </div>
        ))}
      </div>

      {/* Feature cards */}
      <div style={{ display: "flex", gap: 18, marginTop: 56, flexWrap: "wrap", justifyContent: "center",
        maxWidth: 860, position: "relative", zIndex: 1 }}>
        {[
          { icon: "🔮", title: "Multi-Model Forecasting", desc: "LSTM, GRU, XGBoost, and Prophet ensemble predictions with confidence intervals" },
          { icon: "🧠", title: "Explainable AI (XAI)",    desc: "SHAP values and feature attribution showing exactly what drives demand" },
          { icon: "📊", title: "Real-Time Analytics",      desc: "Live dashboards with hourly, daily, and seasonal trend decomposition" },
          { icon: "⚡", title: "Anomaly Detection",        desc: "Smart alerts for demand spikes, grid instability, and unusual patterns" },
        ].map(f => (
          <Card key={f.title} hover glow="cyan" style={{ padding: "22px 24px", flex: "1", minWidth: 190, maxWidth: 220, textAlign: "left" }}>
            <div style={{ fontSize: 28, marginBottom: 10 }}>{f.icon}</div>
            <div style={{ color: C.accent, fontWeight: 700, fontSize: 13, marginBottom: 7 }}>{f.title}</div>
            <div style={{ color: C.textMuted, fontSize: 12, lineHeight: 1.6 }}>{f.desc}</div>
          </Card>
        ))}
      </div>
    </div>
  );
}

// ─── PAGE: Dashboard ──────────────────────────────────────────────
function DashboardPage() {
  const [region, setRegion] = useState("Northeast");
  const [timeRange, setTimeRange] = useState("48h");

  return (
    <div style={{ padding: "78px 28px 40px", maxWidth: 1100, margin: "0 auto" }}>
      {/* Header */}
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 24, flexWrap: "wrap", gap: 12 }}>
        <div>
          <h2 style={{ color: C.text, fontSize: 22, fontWeight: 800, margin: 0 }}>Energy Analytics Dashboard</h2>
          <p style={{ color: C.textDim, fontSize: 12, margin: "3px 0 0" }}>Real-time smart grid monitoring &amp; AI demand forecasting</p>
        </div>
        <div style={{ display: "flex", gap: 8 }}>
          <select value={region} onChange={e => setRegion(e.target.value)} style={{
            background: C.bg2, border: `1px solid ${C.border}`, color: C.textMuted,
            borderRadius: 9, padding: "6px 12px", fontSize: 12, cursor: "pointer",
          }}>
            {REGIONS.map(r => <option key={r}>{r}</option>)}
          </select>
          {["24h", "48h", "7d"].map(t => (
            <button key={t} onClick={() => setTimeRange(t)} style={{
              padding: "6px 12px", borderRadius: 9, border: `1px solid ${timeRange === t ? C.accent : C.border}`,
              background: timeRange === t ? `${C.accent}18` : "transparent",
              color: timeRange === t ? C.accent : C.textMuted, fontSize: 11, fontWeight: 600, cursor: "pointer",
            }}>{t}</button>
          ))}
        </div>
      </div>

      {/* KPI Row */}
      <div style={{ display: "flex", gap: 14, marginBottom: 22, flexWrap: "wrap" }}>
        <KPI label="Current Demand"    value={4287}   unit=" MW" icon="⚡" color={C.accent}  sub="Northeast grid"     trend={2.3}  />
        <KPI label="Next-Hour Forecast" value={4510}  unit=" MW" icon="🔮" color={C.accentB} sub="LSTM ensemble"      trend={5.2}  />
        <KPI label="Peak Load Today"   value={5340}   unit=" MW" icon="📈" color={C.gold}    sub="14:00 predicted"              />
        <KPI label="Grid Utilization"  value={82.4}   unit="%"   icon="🔌" color={C.accentP} sub="of capacity"       trend={-1.1} />
        <KPI label="Forecast Accuracy" value={97.3}   unit="%"   icon="🎯" color={C.green}   sub="MAPE 2.9%"                    />
      </div>

      {/* Main forecast chart */}
      <Card style={{ padding: 24, marginBottom: 22 }}>
        <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 16, flexWrap: "wrap", gap: 8 }}>
          <div>
            <h3 style={{ color: C.text, fontWeight: 700, fontSize: 15, margin: 0 }}>48-Hour Demand Forecast</h3>
            <p style={{ color: C.textDim, fontSize: 11, margin: "3px 0 0" }}>Actual vs AI-predicted with 95% confidence band</p>
          </div>
          <div style={{ display: "flex", gap: 14, alignItems: "center" }}>
            {[
              { color: C.accent,  label: "Actual",   dash: false },
              { color: C.accentB, label: "Forecast",  dash: true  },
            ].map(({ color, label, dash }) => (
              <div key={label} style={{ display: "flex", alignItems: "center", gap: 5 }}>
                <svg width={20} height={10}>
                  <line x1="0" y1="5" x2="20" y2="5" stroke={color} strokeWidth="2"
                    strokeDasharray={dash ? "4 2" : "none"} />
                </svg>
                <span style={{ color: C.textDim, fontSize: 11 }}>{label}</span>
              </div>
            ))}
            <div style={{ display: "flex", alignItems: "center", gap: 5 }}>
              <div style={{ width: 16, height: 8, background: `${C.accentB}30`, borderRadius: 2 }} />
              <span style={{ color: C.textDim, fontSize: 11 }}>CI 95%</span>
            </div>
          </div>
        </div>
        <LineChart actual={ACTUAL_48H} forecast={FORECAST_48} lower={LOWER_48} upper={UPPER_48} labels={HOURS_LABELS} height={220} />
        <div style={{ display: "flex", justifyContent: "space-between", marginTop: 6, fontSize: 10, color: C.textDim, fontFamily: "monospace" }}>
          <span>Today 00:00</span><span>Today 12:00</span><span>Tomorrow 00:00</span><span>Tomorrow 23:00</span>
        </div>
      </Card>

      {/* Row: Weekly bars + Heatmap */}
      <div style={{ display: "flex", gap: 20, marginBottom: 22, flexWrap: "wrap" }}>
        <Card style={{ flex: 1, minWidth: 280, padding: 22 }}>
          <h3 style={{ color: C.text, fontSize: 14, fontWeight: 700, margin: "0 0 4px" }}>Weekly Demand</h3>
          <p style={{ color: C.textDim, fontSize: 11, margin: "0 0 16px" }}>Actual vs predicted (MWh)</p>
          <BarChart labels={WEEKLY_LABELS} actual={WEEKLY_ACTUAL} predicted={WEEKLY_PRED} />
          <div style={{ display: "flex", gap: 14, marginTop: 10 }}>
            {[{ color: C.accent, label: "Actual" }, { color: C.accentB, label: "Predicted" }].map(({ color, label }) => (
              <div key={label} style={{ display: "flex", alignItems: "center", gap: 5 }}>
                <div style={{ width: 8, height: 8, borderRadius: 2, background: color }} />
                <span style={{ color: C.textDim, fontSize: 11 }}>{label}</span>
              </div>
            ))}
          </div>
        </Card>

        <Card style={{ flex: 1.5, minWidth: 320, padding: 22 }}>
          <h3 style={{ color: C.text, fontSize: 14, fontWeight: 700, margin: "0 0 4px" }}>Demand Heatmap</h3>
          <p style={{ color: C.textDim, fontSize: 11, margin: "0 0 14px" }}>Hour × day consumption pattern (MW)</p>
          <DemandHeatmap data={HEATMAP_DATA} />
        </Card>
      </div>

      {/* Alerts */}
      <Card style={{ padding: 22 }}>
        <h3 style={{ color: C.text, fontSize: 14, fontWeight: 700, margin: "0 0 14px" }}>Smart Grid Alerts</h3>
        <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
          <Alert type="warning" msg="Peak demand spike predicted at 14:00–16:00 · Expected +22% above baseline" />
          <Alert type="info"    msg="Weather impact: +3°C above normal forecast → +8% cooling demand uplift" />
          <Alert type="success" msg="Model ensemble confidence 97.3% · All systems nominal" />
          <Alert type="danger"  msg="Grid utilization approaching 90% threshold in Southwest region at 15:00" />
        </div>
      </Card>
    </div>
  );
}

// ─── PAGE: Forecast ───────────────────────────────────────────────
function ForecastPage() {
  const [uploadStatus, setUploadStatus] = useState(null); // null | "loading" | "done"
  const [selectedModel, setSelectedModel] = useState("Ensemble");
  const [horizon, setHorizon] = useState(24);
  const [showResult, setShowResult] = useState(false);

  const handleUpload = name => {
    setUploadStatus("loading");
    setTimeout(() => { setUploadStatus("done"); }, 2400);
  };

  const handleRun = () => {
    setShowResult(false);
    setTimeout(() => setShowResult(true), 1200);
  };

  const forecastData = ACTUAL_48H.slice(0, 24);
  const predData     = Array.from({ length: horizon }, (_, i) =>
    Math.round(forecastData[forecastData.length - 1] * (0.92 + Math.random() * 0.16 + i * 0.002))
  );
  const combined = [...forecastData, ...predData];
  const lowerCI  = combined.map((v, i) => i < 24 ? null : Math.round(v * 0.93));
  const upperCI  = combined.map((v, i) => i < 24 ? null : Math.round(v * 1.07));
  const fCombined = combined.map((v, i) => i < 24 ? null : v);

  return (
    <div style={{ padding: "78px 28px 48px", maxWidth: 1000, margin: "0 auto" }}>
      <div style={{ marginBottom: 26 }}>
        <h2 style={{ color: C.text, fontSize: 22, fontWeight: 800, margin: 0 }}>Demand Forecasting</h2>
        <p style={{ color: C.textDim, fontSize: 12, margin: "4px 0 0" }}>Upload a dataset, configure your model, and generate AI-powered forecasts</p>
      </div>

      <div style={{ display: "flex", gap: 22, flexWrap: "wrap" }}>
        {/* Config panel */}
        <div style={{ flex: 1, minWidth: 260, display: "flex", flexDirection: "column", gap: 18 }}>
          <Card style={{ padding: 22 }}>
            <h3 style={{ color: C.text, fontSize: 13, fontWeight: 700, margin: "0 0 14px" }}>1. Dataset</h3>
            <UploadZone onUpload={handleUpload} status={uploadStatus} />
            {uploadStatus === "done" && (
              <div style={{ marginTop: 10, padding: "9px 12px", background: `${C.green}12`, border: `1px solid ${C.green}30`, borderRadius: 9 }}>
                <span style={{ color: C.green, fontSize: 12, fontWeight: 600 }}>✅ 8,760 rows · 12 features loaded</span>
              </div>
            )}
          </Card>

          <Card style={{ padding: 22 }}>
            <h3 style={{ color: C.text, fontSize: 13, fontWeight: 700, margin: "0 0 14px" }}>2. Model Selection</h3>
            <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
              {MODELS.map(m => (
                <button key={m} onClick={() => setSelectedModel(m)} style={{
                  padding: "9px 14px", borderRadius: 9, textAlign: "left",
                  border: `1px solid ${selectedModel === m ? C.accent : C.border}`,
                  background: selectedModel === m ? `${C.accent}14` : "transparent",
                  color: selectedModel === m ? C.accent : C.textMuted,
                  fontWeight: selectedModel === m ? 700 : 400, fontSize: 13, cursor: "pointer",
                  display: "flex", justifyContent: "space-between",
                }}>
                  <span>{m}</span>
                  {m === "Ensemble" && <span style={{ fontSize: 9, color: C.green, border: `1px solid ${C.green}40`,
                    padding: "1px 5px", borderRadius: 4 }}>BEST</span>}
                </button>
              ))}
            </div>
          </Card>

          <Card style={{ padding: 22 }}>
            <h3 style={{ color: C.text, fontSize: 13, fontWeight: 700, margin: "0 0 14px" }}>3. Forecast Horizon</h3>
            <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
              {[{ h: 6, label: "6 hours · Ultra short-term" }, { h: 24, label: "24 hours · Short-term" },
                { h: 72, label: "72 hours · Medium-term" }, { h: 168, label: "7 days · Long-term" }].map(({ h, label }) => (
                <button key={h} onClick={() => setHorizon(h)} style={{
                  padding: "8px 12px", borderRadius: 8, textAlign: "left",
                  border: `1px solid ${horizon === h ? C.accentB : C.border}`,
                  background: horizon === h ? `${C.accentB}14` : "transparent",
                  color: horizon === h ? C.accentB : C.textMuted, fontSize: 12, cursor: "pointer",
                }}>
                  {label}
                </button>
              ))}
            </div>
            <button onClick={handleRun} style={{
              marginTop: 16, width: "100%", padding: "12px", borderRadius: 10, border: "none",
              background: `linear-gradient(135deg, ${C.accent}, ${C.accentB})`,
              color: "#000", fontWeight: 800, fontSize: 13, cursor: "pointer",
            }}>
              🚀 Run Forecast
            </button>
          </Card>
        </div>

        {/* Results panel */}
        <div style={{ flex: 1.5, minWidth: 300, display: "flex", flexDirection: "column", gap: 20 }}>
          {showResult ? (
            <>
              <Card style={{ padding: 24 }}>
                <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 16 }}>
                  <div>
                    <h3 style={{ color: C.text, fontSize: 14, fontWeight: 700, margin: 0 }}>
                      {selectedModel} — {horizon}h Forecast
                    </h3>
                    <p style={{ color: C.textDim, fontSize: 11, margin: "3px 0 0" }}>Historical + AI prediction with CI bands</p>
                  </div>
                  <div style={{ textAlign: "right" }}>
                    <Neon size={24} color={C.green}>97.3%</Neon>
                    <div style={{ color: C.textDim, fontSize: 10 }}>accuracy</div>
                  </div>
                </div>
                <LineChart actual={combined} forecast={fCombined} lower={lowerCI} upper={upperCI} labels={[]} height={200} />
              </Card>

              <Card style={{ padding: 22 }}>
                <h3 style={{ color: C.text, fontSize: 13, fontWeight: 700, margin: "0 0 14px" }}>Forecast Summary</h3>
                <div style={{ display: "flex", gap: 16, flexWrap: "wrap" }}>
                  {[
                    { label: "Avg Forecast",  val: `${Math.round(predData.reduce((s, v) => s + v, 0) / predData.length).toLocaleString()} MW`, color: C.accent  },
                    { label: "Peak Demand",   val: `${Math.max(...predData).toLocaleString()} MW`,   color: C.gold   },
                    { label: "Min Demand",    val: `${Math.min(...predData).toLocaleString()} MW`,   color: C.accentB},
                    { label: "AI Confidence", val: "97.3%",  color: C.green  },
                  ].map(({ label, val, color }) => (
                    <div key={label} style={{
                      flex: 1, minWidth: 110, padding: "12px 14px",
                      background: `${color}10`, border: `1px solid ${color}25`, borderRadius: 10,
                    }}>
                      <div style={{ color: C.textDim, fontSize: 10, textTransform: "uppercase", letterSpacing: 1, marginBottom: 5 }}>{label}</div>
                      <Neon color={color} size={18} mono>{val}</Neon>
                    </div>
                  ))}
                </div>
              </Card>

              {/* Trend direction */}
              <Card style={{ padding: 22 }}>
                <h3 style={{ color: C.text, fontSize: 13, fontWeight: 700, margin: "0 0 10px" }}>Trend Signals</h3>
                <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
                  <Alert type="warning" msg={`Peak demand forecast: ${Math.max(...predData).toLocaleString()} MW in ${horizon}h window`} />
                  <Alert type="info"    msg="Upward trend detected · Seasonal cooling demand rising" />
                  <Alert type="success" msg={`${selectedModel} ensemble confidence interval ±6% at 95%`} />
                </div>
              </Card>
            </>
          ) : (
            <Card style={{ padding: 48, display: "flex", flexDirection: "column",
              alignItems: "center", justifyContent: "center", minHeight: 320 }}>
              <div style={{ fontSize: 52, opacity: 0.3, marginBottom: 14 }}>🔮</div>
              <p style={{ color: C.textDim, textAlign: "center", fontSize: 13, lineHeight: 1.7, maxWidth: 260 }}>
                Configure your dataset, select a model, set the forecast horizon, then click Run Forecast.
              </p>
            </Card>
          )}
        </div>
      </div>
    </div>
  );
}

// ─── PAGE: XAI ────────────────────────────────────────────────────
function XAIPage() {
  const [model, setModel] = useState("Ensemble");
  return (
    <div style={{ padding: "78px 28px 48px", maxWidth: 1000, margin: "0 auto" }}>
      <div style={{ marginBottom: 26 }}>
        <h2 style={{ color: C.text, fontSize: 22, fontWeight: 800, margin: 0 }}>Explainable AI</h2>
        <p style={{ color: C.textDim, fontSize: 12, margin: "4px 0 0" }}>SHAP feature attribution · Understand what drives electricity demand predictions</p>
      </div>

      <div style={{ display: "flex", gap: 8, marginBottom: 22 }}>
        {MODELS.map(m => (
          <button key={m} onClick={() => setModel(m)} style={{
            padding: "6px 14px", borderRadius: 9, border: `1px solid ${model === m ? C.accent : C.border}`,
            background: model === m ? `${C.accent}14` : "transparent",
            color: model === m ? C.accent : C.textMuted, fontSize: 12, fontWeight: model === m ? 700 : 400, cursor: "pointer",
          }}>{m}</button>
        ))}
      </div>

      <div style={{ display: "flex", gap: 22, flexWrap: "wrap", marginBottom: 22 }}>
        <Card style={{ flex: 1.2, minWidth: 300, padding: 24 }}>
          <h3 style={{ color: C.text, fontSize: 14, fontWeight: 700, margin: "0 0 4px" }}>SHAP Feature Importance</h3>
          <p style={{ color: C.textDim, fontSize: 11, margin: "0 0 18px" }}>
            Contribution of each feature to the {model} prediction
          </p>
          <SHAPChart features={SHAP_FEATURES} />
          <div style={{ display: "flex", gap: 14, marginTop: 16 }}>
            <div style={{ display: "flex", alignItems: "center", gap: 5 }}>
              <div style={{ width: 8, height: 8, borderRadius: 2, background: C.accent }} />
              <span style={{ color: C.textDim, fontSize: 11 }}>Positive impact (increases demand)</span>
            </div>
            <div style={{ display: "flex", alignItems: "center", gap: 5 }}>
              <div style={{ width: 8, height: 8, borderRadius: 2, background: C.red }} />
              <span style={{ color: C.textDim, fontSize: 11 }}>Negative impact</span>
            </div>
          </div>
        </Card>

        <div style={{ flex: 1, minWidth: 260, display: "flex", flexDirection: "column", gap: 18 }}>
          <Card style={{ padding: 22 }}>
            <h3 style={{ color: C.text, fontSize: 13, fontWeight: 700, margin: "0 0 14px" }}>Top Demand Drivers</h3>
            {[
              { name: "Temperature", impact: 38, color: C.gold,   detail: "Cooling/heating load" },
              { name: "Hour of Day", impact: 27, color: C.accent, detail: "Business hours peak" },
              { name: "Lagged Demand", impact: 32, color: C.accentB, detail: "Auto-correlation" },
              { name: "Seasonal Index", impact: 22, color: C.accentP, detail: "Summer/winter peaks" },
            ].map(f => (
              <div key={f.name} style={{ marginBottom: 12 }}>
                <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 4 }}>
                  <span style={{ color: C.textMuted, fontSize: 12 }}>{f.name} <span style={{ color: C.textDim, fontSize: 10 }}>· {f.detail}</span></span>
                  <Neon color={f.color} size={12} mono>{f.impact}%</Neon>
                </div>
                <div style={{ height: 5, background: "rgba(255,255,255,0.05)", borderRadius: 3 }}>
                  <div style={{ height: "100%", width: `${f.impact}%`, background: f.color, borderRadius: 3, opacity: 0.8 }} />
                </div>
              </div>
            ))}
          </Card>

          <Card style={{ padding: 22 }}>
            <h3 style={{ color: C.text, fontSize: 13, fontWeight: 700, margin: "0 0 12px" }}>Interaction Effects</h3>
            {[
              ["Temp × Hour",    "Strong positive synergy during peak heat hours"],
              ["Weekend × Hour", "Demand suppression on weekends"],
              ["Holiday × All",  "Strong demand reducer across all features"],
            ].map(([name, desc]) => (
              <div key={name} style={{ padding: "10px 0", borderBottom: `1px solid ${C.border}` }}>
                <div style={{ color: C.accent, fontSize: 12, fontWeight: 700, marginBottom: 3 }}>{name}</div>
                <div style={{ color: C.textDim, fontSize: 11 }}>{desc}</div>
              </div>
            ))}
          </Card>
        </div>
      </div>

      {/* Waterfall / per-sample explanation */}
      <Card style={{ padding: 24 }}>
        <h3 style={{ color: C.text, fontSize: 14, fontWeight: 700, margin: "0 0 4px" }}>Sample Prediction Explanation</h3>
        <p style={{ color: C.textDim, fontSize: 11, margin: "0 0 18px" }}>
          Contribution breakdown for a single prediction at 14:00 today — {model} output: 5,120 MW
        </p>
        <div style={{ display: "flex", alignItems: "center", gap: 0, flexWrap: "nowrap", overflowX: "auto", paddingBottom: 8 }}>
          {[
            { label: "Base Value",     val: +3200, color: C.textDim  },
            { label: "Temperature",    val: +620,  color: C.gold     },
            { label: "Hour=14",        val: +480,  color: C.accent   },
            { label: "Lag Demand",     val: +390,  color: C.accentB  },
            { label: "Seasonal",       val: +310,  color: C.accentP  },
            { label: "Humidity",       val: +180,  color: C.green    },
            { label: "Weekday",        val: -60,   color: C.red      },
            { label: "Forecast",       val: 5120,  color: C.accent   },
          ].map((f, i, arr) => (
            <div key={f.label} style={{ display: "flex", alignItems: "center", gap: 0, flexShrink: 0 }}>
              <div style={{ textAlign: "center", padding: "0 6px" }}>
                <div style={{ color: f.color, fontSize: 11, fontWeight: 700, fontFamily: "monospace" }}>
                  {i === 0 || i === arr.length - 1 ? `${f.val.toLocaleString()} MW` : `${f.val > 0 ? "+" : ""}${f.val}`}
                </div>
                <div style={{ width: 36, height: 24, borderRadius: 4, background: `${f.color}20`,
                  border: `1px solid ${f.color}40`, margin: "4px auto" }} />
                <div style={{ color: C.textDim, fontSize: 9, maxWidth: 52, textAlign: "center" }}>{f.label}</div>
              </div>
              {i < arr.length - 1 && <span style={{ color: C.textDim, fontSize: 14 }}>→</span>}
            </div>
          ))}
        </div>
      </Card>
    </div>
  );
}

// ─── PAGE: Models ─────────────────────────────────────────────────
function ModelsPage() {
  return (
    <div style={{ padding: "78px 28px 48px", maxWidth: 1000, margin: "0 auto" }}>
      <div style={{ marginBottom: 26 }}>
        <h2 style={{ color: C.text, fontSize: 22, fontWeight: 800, margin: 0 }}>Model Performance</h2>
        <p style={{ color: C.textDim, fontSize: 12, margin: "4px 0 0" }}>Benchmark comparison across all forecasting models · PJM energy dataset</p>
      </div>

      <Card style={{ padding: 24, marginBottom: 22 }}>
        <h3 style={{ color: C.text, fontSize: 14, fontWeight: 700, margin: "0 0 4px" }}>Model Benchmark Leaderboard</h3>
        <p style={{ color: C.textDim, fontSize: 11, margin: "0 0 16px" }}>Lower MAE/RMSE/MAPE and higher R² = better performance</p>
        <ModelTable metrics={MODEL_METRICS} />
      </Card>

      {/* Architecture cards */}
      <div style={{ display: "flex", gap: 18, marginBottom: 22, flexWrap: "wrap" }}>
        {[
          { name: "LSTM", color: C.accent, arch: ["Input (T×F)", "LSTM 128", "Dropout 0.3", "LSTM 64", "Dense 32", "Output"], desc: "Long Short-Term Memory captures long-range temporal dependencies in energy demand." },
          { name: "GRU",  color: C.accentB, arch: ["Input (T×F)", "GRU 128", "Dropout 0.3", "GRU 64", "Dense 32", "Output"], desc: "Gated Recurrent Unit — faster training with comparable accuracy to LSTM." },
          { name: "Ensemble", color: C.green, arch: ["LSTM pred", "GRU pred", "Bi-LSTM pred", "XGBoost pred", "Stacking layer", "Final output"], desc: "Weighted ensemble combining all models via meta-learner for maximum accuracy." },
        ].map(m => (
          <Card key={m.name} style={{ flex: 1, minWidth: 220, padding: 22 }}>
            <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 14 }}>
              <Neon color={m.color} size={15} weight={800}>{m.name}</Neon>
              {m.name === "Ensemble" && (
                <span style={{ fontSize: 9, color: C.green, border: `1px solid ${C.green}40`, padding: "1px 6px", borderRadius: 4 }}>BEST</span>
              )}
            </div>
            <p style={{ color: C.textMuted, fontSize: 11, lineHeight: 1.6, margin: "0 0 14px" }}>{m.desc}</p>
            <div style={{ display: "flex", flexDirection: "column", gap: 5 }}>
              {m.arch.map((layer, i, arr) => (
                <div key={layer} style={{ display: "flex", alignItems: "center", gap: 6 }}>
                  <div style={{
                    flex: 1, padding: "5px 10px", borderRadius: 7, textAlign: "center",
                    background: `${m.color}12`, border: `1px solid ${m.color}30`,
                    color: m.color, fontSize: 11, fontWeight: 600,
                  }}>{layer}</div>
                  {i < arr.length - 1 && <span style={{ color: C.textDim, fontSize: 10 }}>↓</span>}
                </div>
              ))}
            </div>
          </Card>
        ))}
      </div>

      {/* Training config */}
      <Card style={{ padding: 24 }}>
        <h3 style={{ color: C.text, fontSize: 14, fontWeight: 700, margin: "0 0 16px" }}>Training Configuration</h3>
        <div style={{ display: "flex", gap: 20, flexWrap: "wrap" }}>
          {[
            { title: "Data Pipeline", items: [["Dataset","PJM Energy 2002–2018"],["Features","Temp, Humidity, Hour, DoW, Holiday"],["Window","168h lookback (1 week)"],["Split","70/15/15 train/val/test"],["Normalization","MinMaxScaler"]] },
            { title: "Training Setup", items: [["Optimizer","AdamW (lr=1e-3)"],["Scheduler","CosineAnnealingLR"],["Batch Size","32"],["Epochs","100 w/ early stopping"],["Dropout","0.3"]] },
            { title: "Evaluation",    items: [["MAE (Ensemble)","129 MW"],["RMSE","183 MW"],["MAPE","2.9%"],["R² Score","0.973"],["Inference","47ms avg"]] },
          ].map(({ title, items }) => (
            <div key={title} style={{ flex: 1, minWidth: 200 }}>
              <div style={{ color: C.accent, fontSize: 12, fontWeight: 700, marginBottom: 10 }}>{title}</div>
              {items.map(([k, v]) => (
                <div key={k} style={{ display: "flex", justifyContent: "space-between", padding: "5px 0", borderBottom: `1px solid ${C.border}` }}>
                  <span style={{ color: C.textDim, fontSize: 12 }}>{k}</span>
                  <span style={{ color: C.text, fontSize: 12, fontFamily: "monospace" }}>{v}</span>
                </div>
              ))}
            </div>
          ))}
        </div>
      </Card>
    </div>
  );
}

// ─── Root App ─────────────────────────────────────────────────────
export default function App() {
  const [tab, setTab] = useState("home");

  return (
    <div style={{ minHeight: "100vh", background: C.bg0, color: C.text,
      fontFamily: "'Inter', system-ui, sans-serif", position: "relative" }}>
      <style>{`
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700;800;900&display=swap');
        * { box-sizing: border-box; margin: 0; padding: 0; }
        body { background: ${C.bg0}; }
        select option { background: ${C.bg2}; }
        @keyframes pulse { 0%,100%{transform:scale(1);opacity:1} 50%{transform:scale(1.4);opacity:0.5} }
        ::-webkit-scrollbar { width: 5px; height: 5px; }
        ::-webkit-scrollbar-track { background: transparent; }
        ::-webkit-scrollbar-thumb { background: rgba(0,245,196,0.25); border-radius: 4px; }
        .pulse-dot { animation: pulse 1s ease-in-out infinite; }
      `}</style>

      {/* Ambient glow blobs */}
      <div style={{ position: "fixed", width: 500, height: 500, borderRadius: "50%", top: -150, left: -150,
        background: C.accent, filter: "blur(100px)", opacity: 0.05, pointerEvents: "none", zIndex: 0 }} />
      <div style={{ position: "fixed", width: 400, height: 400, borderRadius: "50%", bottom: -100, right: -100,
        background: C.accentP, filter: "blur(100px)", opacity: 0.06, pointerEvents: "none", zIndex: 0 }} />

      <ParticleField />

      <div style={{ position: "relative", zIndex: 1 }}>
        <Navbar tab={tab} setTab={setTab} />
        {tab === "home"     && <HomePage setTab={setTab} />}
        {tab === "dash"     && <DashboardPage />}
        {tab === "forecast" && <ForecastPage />}
        {tab === "xai"      && <XAIPage />}
        {tab === "models"   && <ModelsPage />}
      </div>
    </div>
  );
}

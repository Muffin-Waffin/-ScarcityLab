import type {
  ClassifierName,
  FidelityRecord,
  GeneratorName,
  MetricKey,
  StudioGeneratorResult,
  ThemeMode,
  UtilityRecord,
} from '../types';

export function getSeriesMeta(theme: ThemeMode): Record<
  GeneratorName,
  { label: string; color: string; dash?: string; shape: 'square' | 'circle' | 'triangle' | 'diamond' }
> {
  return {
    real_only: {
      label: 'Real-only',
      color: theme === 'dark' ? '#F7F6F5' : '#111111',
      dash: '5 4',
      shape: 'square',
    },
    gaussian_copula: {
      label: 'Gaussian Copula',
      color: theme === 'dark' ? '#56B4E9' : '#0072B2',
      shape: 'circle',
    },
    ctgan: { label: 'CTGAN', color: '#E69F00', shape: 'triangle' },
    tvae: { label: 'TVAE', color: '#009E73', shape: 'diamond' },
    smote: { label: 'SMOTE', color: '#D55E00', shape: 'square' },
  };
}

function Marker({
  shape,
  x,
  y,
  color,
  stroke,
  title,
  className,
}: {
  shape: 'square' | 'circle' | 'triangle' | 'diamond';
  x: number;
  y: number;
  color: string;
  stroke: string;
  title: string;
  className?: string;
}) {
  return (
    <g className={className} style={{ transformOrigin: `${x}px ${y}px` }}>
      <title>{title}</title>
      {shape === 'circle' && <circle cx={x} cy={y} r={4.5} fill={color} stroke={stroke} strokeWidth={1.2} />}
      {shape === 'triangle' && (
        <polygon points={`${x},${y - 5} ${x + 5},${y + 4} ${x - 5},${y + 4}`} fill={color} stroke={stroke} strokeWidth={1} />
      )}
      {shape === 'diamond' && (
        <polygon points={`${x},${y - 5.5} ${x + 5.5},${y} ${x},${y + 5.5} ${x - 5.5},${y}`} fill={color} stroke={stroke} strokeWidth={1} />
      )}
      {shape === 'square' && <rect x={x - 4} y={y - 4} width={8} height={8} fill={color} stroke={stroke} strokeWidth={1} />}
    </g>
  );
}

export function ScarcityLineChart({
  utility,
  classifier,
  ratio,
  metric,
  theme,
}: {
  utility: UtilityRecord[];
  classifier: ClassifierName;
  ratio: number;
  metric: MetricKey;
  theme: ThemeMode;
}) {
  const scarcities = [0.1, 0.25, 0.5, 0.75];
  const generators: GeneratorName[] = ['real_only', 'gaussian_copula', 'ctgan', 'tvae'];
  const metaMap = getSeriesMeta(theme);
  const gridColor = theme === 'dark' ? 'rgba(247,246,245,0.1)' : 'rgba(17,17,17,0.1)';
  const textColor = theme === 'dark' ? '#8E959F' : '#5C5C5C';
  const markerStroke = theme === 'dark' ? '#0A0B0D' : '#FFFFFF';

  const rows = utility.filter(
    (r) => r.classifier === classifier && (r.generator === 'real_only' || Number(r.synthetic_ratio) === ratio)
  );
  if (!rows.length) return <p className="pane-meta">No utility data available.</p>;

  const vals = rows.map((r) => Number(r[metric])).filter((v) => !Number.isNaN(v));
  const minV = Math.max(0, Math.floor((Math.min(...vals) - 0.05) * 10) / 10);
  const maxV = Math.min(1, Math.ceil((Math.max(...vals) + 0.05) * 10) / 10);

  const W = 540;
  const H = 250;
  const padL = 46;
  const padR = 22;
  const padT = 16;
  const padB = 32;
  const xPos = (idx: number) => padL + (idx / (scarcities.length - 1)) * (W - padL - padR);
  const yPos = (v: number) => padT + (1 - (v - minV) / (maxV - minV || 1)) * (H - padT - padB);

  return (
    <svg viewBox={`0 0 ${W} ${H}`} style={{ width: '100%', height: 'auto', display: 'block' }} role="img">
      {[0, 1, 2, 3, 4].map((i) => {
        const v = minV + ((maxV - minV) * i) / 4;
        const y = yPos(v);
        return (
          <g key={i}>
            <line x1={padL} y1={y} x2={W - padR} y2={y} stroke={gridColor} />
            <text x={padL - 8} y={y + 4} textAnchor="end" fontSize={11} fill={textColor} fontFamily="JetBrains Mono, monospace">
              {v.toFixed(2)}
            </text>
          </g>
        );
      })}
      {scarcities.map((s, idx) => (
        <text key={s} x={xPos(idx)} y={H - 10} textAnchor="middle" fontSize={11} fill={textColor} fontFamily="JetBrains Mono, monospace">
          {Math.round(s * 100)}%
        </text>
      ))}
      {generators.map((gen) => {
        const meta = metaMap[gen];
        const pts = scarcities
          .map((s, idx) => {
            const match = rows.find((r) => r.generator === gen && Math.abs(r.scarcity_level - s) < 1e-4);
            return match ? { x: xPos(idx), y: yPos(Number(match[metric])), val: Number(match[metric]), s } : null;
          })
          .filter((p): p is { x: number; y: number; val: number; s: number } => Boolean(p));

        const pathD = pts.map((p, i) => `${i === 0 ? 'M' : 'L'}${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(' ');
        return (
          <g key={gen}>
            {pts.length >= 2 && (
              <path
                className="scarcity-path"
                d={pathD}
                fill="none"
                stroke={meta.color}
                strokeWidth={2.2}
                strokeDasharray={meta.dash}
              />
            )}
            {pts.map((p) => (
              <Marker
                key={`${gen}-${p.s}`}
                shape={meta.shape}
                x={p.x}
                y={p.y}
                color={meta.color}
                stroke={markerStroke}
                title={`${meta.label} (${Math.round(p.s * 100)}%): ${p.val.toFixed(4)}`}
              />
            ))}
          </g>
        );
      })}
    </svg>
  );
}

export function RatioDeltaChart({
  utility,
  classifier,
  theme,
}: {
  utility: UtilityRecord[];
  classifier: ClassifierName;
  theme: ThemeMode;
}) {
  const aug = utility.filter((r) => r.classifier === classifier && r.generator !== 'real_only');
  if (!aug.length) return <p className="pane-meta">No ratio data available.</p>;

  const metaMap = getSeriesMeta(theme);
  const axisColor = theme === 'dark' ? 'rgba(247,246,245,0.35)' : 'rgba(17,17,17,0.35)';
  const textColor = theme === 'dark' ? '#8E959F' : '#5C5C5C';
  const ratios = [0.5, 1.0, 2.0];
  const gens: Array<Exclude<GeneratorName, 'real_only'>> = ['gaussian_copula', 'ctgan', 'tvae'];

  const bars = ratios.flatMap((ratio) =>
    gens.map((gen) => {
      const sub = aug.filter((r) => Number(r.synthetic_ratio) === ratio && r.generator === gen);
      const meanDelta = sub.reduce((acc, r) => acc + Number(r.f1_delta || 0), 0) / (sub.length || 1);
      return { ratio, gen, meanDelta };
    })
  );

  const maxAbs = Math.max(0.05, ...bars.map((b) => Math.abs(b.meanDelta)));
  const W = 540;
  const H = 250;
  const padL = 52;
  const padR = 20;
  const padT = 18;
  const padB = 34;
  const plotH = H - padT - padB;
  const yZero = padT + plotH / 2;
  const yScale = (val: number) => yZero - (val / maxAbs) * (plotH / 2 - 8);
  const groupW = (W - padL - padR) / ratios.length;
  const barW = 28;

  return (
    <svg viewBox={`0 0 ${W} ${H}`} style={{ width: '100%', height: 'auto', display: 'block' }} role="img">
      <line x1={padL} y1={yZero} x2={W - padR} y2={yZero} stroke={axisColor} strokeWidth={1.2} />
      <text x={padL - 8} y={yZero + 4} textAnchor="end" fontSize={11} fill={textColor} fontFamily="JetBrains Mono, monospace">0.00</text>
      <text x={padL - 8} y={padT + 8} textAnchor="end" fontSize={11} fill={textColor} fontFamily="JetBrains Mono, monospace">+{maxAbs.toFixed(2)}</text>
      <text x={padL - 8} y={H - padB} textAnchor="end" fontSize={11} fill={textColor} fontFamily="JetBrains Mono, monospace">-{maxAbs.toFixed(2)}</text>

      {ratios.map((ratio, gIdx) => {
        const gx = padL + gIdx * groupW + groupW / 2;
        return (
          <g key={ratio}>
            <text x={gx} y={H - 10} textAnchor="middle" fontSize={11} fill={textColor} fontFamily="JetBrains Mono, monospace">
              {ratio.toFixed(1)}x
            </text>
            {gens.map((gen, bIdx) => {
              const item = bars.find((b) => b.ratio === ratio && b.gen === gen);
              const val = item?.meanDelta ?? 0;
              const bx = gx + (bIdx - 1) * (barW + 6) - barW / 2;
              const yTop = val >= 0 ? yScale(val) : yZero;
              const h = Math.max(2, Math.abs(yScale(val) - yZero));
              const fill = val >= 0 ? '#009E73' : '#D55E00';
              return (
                <g key={`${ratio}-${gen}`}>
                  <title>{`${metaMap[gen].label} @ ${ratio}x: ${val >= 0 ? '+' : ''}${val.toFixed(4)}`}</title>
                  <rect x={bx} y={yTop} width={barW} height={h} fill={fill} />
                </g>
              );
            })}
          </g>
        );
      })}
    </svg>
  );
}

export function FidelityScatterChart({
  utility,
  fidelity,
  theme,
}: {
  utility: UtilityRecord[];
  fidelity: FidelityRecord[];
  theme: ThemeMode;
}) {
  const metaMap = getSeriesMeta(theme);
  const axisColor = theme === 'dark' ? 'rgba(247,246,245,0.3)' : 'rgba(17,17,17,0.3)';
  const textColor = theme === 'dark' ? '#8E959F' : '#5C5C5C';
  const markerStroke = theme === 'dark' ? '#0A0B0D' : '#FFFFFF';

  const points = utility
    .filter((u) => u.generator !== 'real_only')
    .map((u) => {
      const f = fidelity.find(
        (x) =>
          x.generator === u.generator &&
          Math.abs(x.scarcity_level - u.scarcity_level) < 1e-4 &&
          Number(x.synthetic_ratio) === Number(u.synthetic_ratio)
      );
      return f ? { ks: f.mean_ks_stat, delta: u.f1_delta, gen: u.generator, clf: u.classifier } : null;
    })
    .filter((p): p is NonNullable<typeof p> => Boolean(p));

  if (!points.length) return <p className="pane-meta">No fidelity data available.</p>;

  const W = 540;
  const H = 220;
  const padL = 50;
  const padR = 20;
  const padT = 16;
  const padB = 30;
  const maxKs = Math.max(0.4, ...points.map((p) => p.ks));
  const maxAbsD = Math.max(0.12, ...points.map((p) => Math.abs(p.delta)));

  const xPos = (ks: number) => padL + (ks / maxKs) * (W - padL - padR);
  const yPos = (d: number) => padT + (1 - (d + maxAbsD) / (2 * maxAbsD)) * (H - padT - padB);
  const yZero = yPos(0);

  return (
    <svg viewBox={`0 0 ${W} ${H}`} style={{ width: '100%', height: 'auto', display: 'block' }} role="img">
      <line x1={padL} y1={yZero} x2={W - padR} y2={yZero} stroke={axisColor} strokeDasharray="4 3" />
      <text x={padL - 8} y={yZero + 4} textAnchor="end" fontSize={11} fill={textColor} fontFamily="JetBrains Mono, monospace">0.00</text>
      <text x={padL} y={H - 8} fontSize={11} fill={textColor} fontFamily="JetBrains Mono, monospace">0.00 KS</text>
      <text x={W - padR} y={H - 8} textAnchor="end" fontSize={11} fill={textColor} fontFamily="JetBrains Mono, monospace">{maxKs.toFixed(2)} KS</text>
      {points.map((p, idx) => {
        const meta = metaMap[p.gen];
        return (
          <Marker
            key={idx}
            className="scatter-dot"
            shape={meta.shape}
            x={xPos(p.ks)}
            y={yPos(p.delta)}
            color={meta.color}
            stroke={markerStroke}
            title={`${meta.label} (${p.clf}): KS=${p.ks.toFixed(3)}, F1 delta=${p.delta.toFixed(4)}`}
          />
        );
      })}
    </svg>
  );
}

export function StudioUtilityBarChart({
  baselineF1,
  results,
  theme,
}: {
  baselineF1: number;
  results: StudioGeneratorResult[];
  theme: ThemeMode;
}) {
  const metaMap = getSeriesMeta(theme);
  const textColor = theme === 'dark' ? '#8E959F' : '#5C5C5C';
  const gridColor = theme === 'dark' ? 'rgba(247,246,245,0.1)' : 'rgba(17,17,17,0.1)';

  const items = [
    { key: 'real_only' as GeneratorName, label: 'Real-only', f1: baselineF1 },
    ...results.map((r) => ({
      key: r.generator as GeneratorName,
      label: metaMap[r.generator]?.label || r.generator,
      f1: r.utility.f1,
    })),
  ];

  const W = 500;
  const H = 220;
  const padL = 44;
  const padR = 16;
  const padT = 22;
  const padB = 34;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;
  const barW = Math.min(64, plotW / items.length - 20);

  return (
    <svg viewBox={`0 0 ${W} ${H}`} style={{ width: '100%', height: 'auto', display: 'block' }} role="img">
      {[0, 0.25, 0.5, 0.75, 1.0].map((v) => {
        const y = padT + (1 - v) * plotH;
        return (
          <g key={v}>
            <line x1={padL} y1={y} x2={W - padR} y2={y} stroke={gridColor} />
            <text x={padL - 6} y={y + 4} textAnchor="end" fontSize={10} fill={textColor} fontFamily="JetBrains Mono, monospace">
              {v.toFixed(2)}
            </text>
          </g>
        );
      })}
      {items.map((item, idx) => {
        const cx = padL + ((idx + 0.5) / items.length) * plotW;
        const h = Math.max(2, item.f1 * plotH);
        const y = padT + plotH - h;
        const color = metaMap[item.key]?.color || '#0F766E';
        return (
          <g key={item.key}>
            <rect x={cx - barW / 2} y={y} width={barW} height={h} fill={color} />
            <text x={cx} y={y - 5} textAnchor="middle" fontSize={11} fill={textColor} fontFamily="JetBrains Mono, monospace">
              {item.f1.toFixed(3)}
            </text>
            <text x={cx} y={H - 10} textAnchor="middle" fontSize={11} fill={textColor} fontFamily="JetBrains Mono, monospace">
              {item.label}
            </text>
          </g>
        );
      })}
    </svg>
  );
}

export function DistributionOverlayChart({
  dist,
  generator,
  theme,
}: {
  dist: StudioGeneratorResult['distribution'];
  generator: GeneratorName;
  theme: ThemeMode;
}) {
  if (!dist.feature || !dist.bins.length) {
    return <p className="pane-meta">No numeric feature distribution available.</p>;
  }
  const metaMap = getSeriesMeta(theme);
  const textColor = theme === 'dark' ? '#8E959F' : '#5C5C5C';
  const gridColor = theme === 'dark' ? 'rgba(247,246,245,0.1)' : 'rgba(17,17,17,0.1)';
  const realColor = metaMap.real_only.color;
  const synthColor = metaMap[generator]?.color || '#0F766E';

  const maxD = Math.max(0.1, ...dist.real_density, ...dist.synth_density);
  const W = 500;
  const H = 220;
  const padL = 44;
  const padR = 16;
  const padT = 20;
  const padB = 34;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;
  const groupW = plotW / dist.bins.length;
  const bw = Math.max(6, groupW * 0.36);

  return (
    <svg viewBox={`0 0 ${W} ${H}`} style={{ width: '100%', height: 'auto', display: 'block' }} role="img">
      {[0, 0.5, 1].map((f) => {
        const y = padT + (1 - f) * plotH;
        return (
          <g key={f}>
            <line x1={padL} y1={y} x2={W - padR} y2={y} stroke={gridColor} />
            <text x={padL - 6} y={y + 4} textAnchor="end" fontSize={10} fill={textColor} fontFamily="JetBrains Mono, monospace">
              {(maxD * f).toFixed(2)}
            </text>
          </g>
        );
      })}
      {dist.bins.map((label, idx) => {
        const gx = padL + idx * groupW + groupW / 2;
        const rh = (dist.real_density[idx] / maxD) * plotH;
        const sh = (dist.synth_density[idx] / maxD) * plotH;
        return (
          <g key={label}>
            <title>{`${dist.feature} [${label}]: Real=${dist.real_density[idx].toFixed(3)}, Synth=${dist.synth_density[idx].toFixed(3)}`}</title>
            <rect x={gx - bw - 1} y={padT + plotH - rh} width={bw} height={Math.max(1, rh)} fill={realColor} opacity={0.78} />
            <rect x={gx + 1} y={padT + plotH - sh} width={bw} height={Math.max(1, sh)} fill={synthColor} opacity={0.9} />
          </g>
        );
      })}
      <text x={padL} y={H - 10} fontSize={10} fill={textColor} fontFamily="JetBrains Mono, monospace">
        {dist.feature} (Real vs. {metaMap[generator]?.label || generator})
      </text>
    </svg>
  );
}
